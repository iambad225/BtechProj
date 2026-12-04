"""The whole firmware loop on a REAL recording replay, through the virtual STM32 (the firmware's
own C code, f32 build as on the board), with this script standing in for the GUI.

A. MI loop: START -> MI on the newest 2 s -> MOVE -> EVNT (feedback onset) -> ErrP -> keep / veto
   -> HOLD -> ...; each MI and ErrP probability is checked against biopipe on the same samples,
   each verdict against the veto threshold, and the stepper's final position against the moves kept.
   By default every move follows the MI decision (no deliberate errors); A2 turns on 30 %
   deliberate wrong moves.
B. No EVNT from the PC -> verdict "none" and the move is undone.
C. EVNT far from the move -> rejected, move undone.
D. SPACE stop (RUN0 0) mid-cycle; E. EEG stops arriving -> eeg_stale stop.
F. Arrow-key fallback: MANU moves, with 30 % deliberate wrong moves turned on.
G. EMG start / stop: single clench -> START, double -> STOP, EMG link lost -> STOP; SPACE start is
   refused in EMG mode, SPACE stop is not. The bursts are real muscle bursts from the EEG
   recordings spliced into real rest EEG: the repo has no wrist-EMG recording yet, and the jaw
   clenches of the mi-jaw session raise muscle-band power by only 0-19 % per cue - too little for
   an on/off detector. So this checks the detector's timing logic, not wrist-EMG thresholds.
H. Stepper: half-step sequence, ramp, coil release.

    python Tests/test_loop_real.py
"""
from __future__ import annotations

import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIOPIPE = HERE.parents[2] / "biopipe"
sys.path.insert(0, str(BIOPIPE))

from core.eeg_models import causal_bandpass, epoch_signal                    # noqa: E402
from core.eeg_training import ERRP_BAND, ERRP_TMAX, ERRP_TMIN, MI_BAND       # noqa: E402
from core.stm32_link import (HostTransport, STM32Link, KIND_ERRP, KIND_MI,  # noqa: E402
                             EMGForwarder, LinkError, MANUAL_LEFT, MANUAL_RIGHT, emg_uart_frames, ppm)
from storage.models import load_model                                       # noqa: E402
from storage.recordings import load_session                                 # noqa: E402
from storage import stm32_export as X                                       # noqa: E402

DATA = BIOPIPE / "data" / "training"
MODELS = BIOPIPE / "models"
FS = 250
FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


class Bench:
    """Streams EEG (and optionally EMG) into the virtual MCU in 20 ms blocks on a simulated clock."""

    def __init__(self, sig, pair, cfg):
        self.tr = HostTransport("f32", real_clock=False)
        self.link = STM32Link(self.tr)
        self.sig, self.n, self.ms = sig, 0, 0
        self.trace = []
        for key, kind in (("mi", KIND_MI), ("errp", KIND_ERRP)):
            self.link.upload_model(kind, pair[key]["blob"], pair[key]["id"])
        self.link.configure(cfg)

    def step(self, k=5, emg=None, emg_uart=None, eeg=True):
        self.ms += 4 * k
        self.tr.set_ms(self.ms)
        if eeg:
            self.link.send_eeg(self.n, self.sig[self.n:self.n + k])
            self.n += k
        if emg is not None:
            self.link.inject_emg(emg)
        if emg_uart is not None:
            self.tr.emg_bytes(emg_uart)
        self.tr.tick(40 * k)                          # 10 kHz stepper ticks
        self.link.pump()
        out = []
        while not self.link.events.empty():
            tag, d, _ = self.link.events.get()
            out.append((tag, d))
            self.trace.append((self.n, tag, d))
        return out


def models():
    em, emeta = load_model(MODELS / "Amogh_cursor_bal0.84")
    mm, mmeta = load_model(MODELS / "amogh_mi_1st_trial_bal0.64")
    pair = X.export_pair(mm, mmeta, MODELS / "amogh_mi_1st_trial_bal0.64",
                         em, emeta, MODELS / "Amogh_cursor_bal0.84")
    return em, mm, pair


def ref_probs(sig, em, mm):
    f_mi, f_ep = causal_bandpass(sig, FS, *MI_BAND), causal_bandpass(sig, FS, *ERRP_BAND)
    side = getattr(mm, "side", mm)
    col_right = 1 if "right" in side.classes[1].lower() else 0

    def p_right(end):
        return float(side.predict_proba([f_mi[end - 500:end]])[0][col_right])

    def p_err(ev):
        ep = epoch_signal(f_ep, FS, [ev], ERRP_TMIN, ERRP_TMAX, baseline=(ERRP_TMIN, 0.0))[0]
        return float(em.proba_error([ep])[0])
    return p_right, p_err


def scenario_mi_loop(sig, em, mm, pair):
    print("A. MI loop on the real replay (veto 0.5, feedback onset = move + 8 samples)")
    cfg = dict(settle_ms=2000, mi_ms=3000, hold_ms=1500, veto=0.5, step_deg_x10=300)
    b = Bench(sig, pair, cfg)
    p_right, p_err = ref_probs(sig, em, mm)
    b.step(50)
    b.link.run(True)
    mi, errp, moves, kept = [], [], {}, 0
    while b.n < sig.shape[0] - 300:
        for tag, d in b.step():
            if tag == "MOVE":
                seq = int(d["seq"]); moves[seq] = d
                b.link.event(seq, int(d["idx"]) + 8)              # the PC's onset index
            elif tag == "MI":
                mi.append((int(d["end"]), ppm(d["pr"]), d["side"]))
            elif tag == "ERRP":
                errp.append((int(d["seq"]), int(d["ev"]), ppm(d["p"]), d["verdict"], int(d["pos"])))
    b.link.run(False)
    for _ in range(100):
        b.step(eeg=True) if b.n < sig.shape[0] - 5 else b.step(eeg=False)
    dmi = max(abs(pr - p_right(e)) for e, pr, _ in mi)
    derr = max(abs(p - p_err(ev)) for _, ev, p, _, _ in errp)
    check(len(mi) >= 20, f"{len(mi)} MI decisions, {len(errp)} ErrP verdicts over {b.n / FS:.0f} s")
    check(dmi < 2e-3, f"MI P(right) vs biopipe on the same window: max |d| = {dmi:.2e}")
    check(derr < 2e-3, f"ErrP P(error) vs biopipe on the same epoch: max |d| = {derr:.2e}")
    check(all((v == "veto") == (p >= 0.5) for _, _, p, v, _ in errp), "every verdict = (P(error) >= veto)")
    sides = {i + 1: s for i, (_, _, s) in enumerate(mi)}
    check(all(d["flip"] == "0" and d["dir"] == d["intended"] == sides[q] for q, d in moves.items()),
          "no deliberate errors by default: every move goes where MI decided")
    steps = round(300 * 4096 / 3600)
    expect = 0
    for seq, ev, p, v, pos in errp:
        if v == "keep":
            expect += steps if moves[seq]["dir"] == "L" else -steps
    pos, coils = b.tr.motor()
    check(pos == expect == errp[-1][4], f"motor at {pos} half-steps = sum of kept moves ({expect}); "
          f"left = clockwise (+)")
    check(coils == 0, "coils released after the last move")
    ends = [e for e, _, _ in mi]
    gaps = np.diff(ends)
    # MI -> move -> onset(+8) -> epoch end (+200) -> hold 375 -> MI 750 (+ poll granularity)
    check(all(1330 <= g <= 1345 for g in gaps), f"cycle length {gaps.min()}-{gaps.max()} samples "
          f"({gaps.min() / FS:.2f}-{gaps.max() / FS:.2f} s)")
    vet = sum(v == "veto" for *_, v, _ in errp)
    print(f"        vetoes {vet}/{len(errp)}; sides L/R = {sum(s == 'L' for *_, s in mi)}/"
          f"{sum(s == 'R' for *_, s in mi)}")
    return b


def scenario_mi_flips(sig, pair):
    print("A2. MI loop with 'add deliberate wrong moves' on (30 %)")
    b = Bench(sig, pair, dict(settle_ms=2000, mi_ms=3000, hold_ms=1500, flip_pct=30))
    b.step(50); b.link.run(True)
    mi, moves = [], []
    while b.n < sig.shape[0] - 300:
        for tag, d in b.step():
            if tag == "MI":
                mi.append(d["side"])
            elif tag == "MOVE":
                moves.append(d)
                b.link.event(int(d["seq"]), int(d["idx"]) + 8)
    fl = [d for d in moves if d["flip"] == "1"]
    check(all(d["intended"] == mi[i] for i, d in enumerate(moves)), "MOVE carries the MI decision as 'intended'")
    check(all((d["dir"] != d["intended"]) == (d["flip"] == "1") for d in moves),
          "a deliberate error moves against the MI decision, every other move with it")
    check(4 <= len(fl) <= 20, f"{len(fl)}/{len(moves)} deliberate errors (expected about {0.3 * len(moves):.0f})")


def scenario_faults(sig, pair):
    print("B-E. no feedback index, a wrong one, SPACE stop, EEG lost")
    cfg = dict(settle_ms=600, mi_ms=2000, hold_ms=400, event_timeout_ms=500)
    b = Bench(sig, pair, cfg)
    b.step(600); b.link.run(True)
    got = []
    while not any(t == "ERRP" for t, _ in got) and b.n < 6000:
        got += b.step()                                            # never answer the MOVE
    e = next(d for t, d in got if t == "ERRP")
    mv = next(d for t, d in got if t == "MOVE")
    check(e["verdict"] == "none" and int(e["pos"]) == int(mv["from"]),
          "B: no EVNT within 500 ms -> verdict none, move undone")
    got = []
    while not any(t == "MOVE" for t, _ in got):
        got += b.step()
    mv = next(d for t, d in got if t == "MOVE")
    b.link.event(int(mv["seq"]), int(mv["idx"]) + 2000)
    got = b.step()
    e = next((d for t, d in got if t == "ERRP"), None)
    check(e is not None and e["verdict"] == "none" and any(t == "ERR" for t, _ in got),
          "C: onset 8 s after the move -> ERR:EVENT_OUT_OF_RANGE, verdict none, undone")
    got = []
    while not any(t == "STATE" and d["s"] == "MI" for t, d in got):
        got += b.step()
    b.step(50)
    b.link.run(False)
    got = b.step()
    check(any(t == "STOP" and d["src"] == "pc" for t, d in got), "D: SPACE (RUN0 0) during MI -> STOP:src=pc")
    b.link.run(True)
    b.step(300)
    got = []
    for _ in range(40):
        got += b.step(eeg=False)                                   # 800 ms without EEG
    check(any(t == "STOP" and d["src"] == "eeg_stale" for t, d in got), "E: EEG missing > 500 ms -> STOP:src=eeg_stale")


def scenario_manual(sig, pair):
    print("F. arrow-key fallback, 30 % deliberate wrong moves")
    cfg = dict(manual=1, flip_pct=30, settle_ms=400, hold_ms=300)
    b = Bench(sig, pair, cfg)
    b.step(600); b.link.run(True)
    rng = np.random.default_rng(1)
    moves = []
    while len(moves) < 60 and b.n < sig.shape[0] - 300:
        for t, d in b.step():
            if t == "STATE" and d["s"] == "MANUAL":
                b.link.manual(MANUAL_LEFT if rng.random() < 0.5 else MANUAL_RIGHT)
            elif t == "MOVE":
                moves.append(d)
                b.link.event(int(d["seq"]), int(d["idx"]) + 8)
    flips = [int(d["flip"]) for d in moves]
    ok_dir = all((d["dir"] != d["intended"]) == (d["flip"] == "1") for d in moves)
    check(len(moves) == 60 and ok_dir, f"{len(moves)} key moves; a flipped move goes the other way")
    check(8 <= sum(flips) <= 30, f"{sum(flips)}/60 flipped (expected about 18)")


def real_burst():
    """The clearest real local muscle burst in the recordings: FC6 of the MI session at sample
    26013 (~0.1 s, envelope 9x rest), with 0.1 s margins, its endpoints levelled so splicing
    adds no step."""
    s = load_session(DATA / "eeg_amogh-mi-1_20261204_110827")[0][:, 2]
    seg = s[26013 - 25:26013 + 26 + 25].astype(float)
    return seg - np.linspace(seg[0], seg[-1], len(seg))


def scenario_emg(sig, pair):
    print("G. EMG start / stop (real bursts spliced into real rest EEG; 250 Hz)")
    rest = load_session(DATA / "eeg_amogh-mi-1_20261204_110827")[0][:, 5]        # C4, quiet
    rest = rest[2000:] - rest[2000]
    burst = real_burst()
    # the burst is a ~0.1 s twitch, shorter than a deliberate clench: 40 ms minimum here
    # (the GUI default is 80 ms)
    cfg = dict(emg_enable=1, emg_fs=250, emg_on=5.0, emg_off=2.5, emg_min_on_ms=40,
               emg_double_ms=600, emg_stale_ms=300, settle_ms=2000, mi_ms=3000)
    b = Bench(sig, pair, cfg)
    pos = [0]

    def emg_block(k, extra=None):
        x = rest[pos[0]:pos[0] + k].copy()
        if extra is not None:
            x[:len(extra)] += extra[:k]
        pos[0] += k
        return x

    pending = []

    def run(seconds, uart=False):
        got = []
        for _ in range(int(seconds * FS / 5)):
            add = None
            if pending:
                add = pending[0][:5]; pending[0] = pending[0][5:]
                if not len(pending[0]):
                    pending.pop(0)
            x = emg_block(5, add)
            got += b.step(emg=None if uart else x, emg_uart=emg_uart_frames(x) if uart else None)
        return got

    got = run(1.0)
    try:
        b.link.request(b"RUN0\x01", "START", timeout=0.2)
        refused = False
    except LinkError as e:
        refused = "START_IS_EMG" in str(e)
    check(refused, "SPACE start refused in EMG mode (ERR:START_IS_EMG)")
    pending.append(burst.copy())
    got = run(1.5)
    cl = [d for t, d in got if t == "CLENCH"]
    check(len(cl) == 1 and cl[0]["type"] == "single" and any(t == "START" and d["src"] == "emg" for t, d in got),
          "single clench -> CLENCH single, START:src=emg (after the 600 ms double window)")
    got = run(2.0)
    gap = np.zeros(int(0.3 * FS))
    pending.append(np.concatenate([burst, gap, burst]))
    got = run(1.5)
    cl = [d for t, d in got if t == "CLENCH"]
    check(len(cl) == 1 and cl[0]["type"] == "double" and any(t == "STOP" and d["src"] == "emg" for t, d in got),
          "double clench (0.3 s apart) -> CLENCH double, STOP:src=emg")
    pending.append(burst.copy())
    got = run(1.5, uart=True)                                      # the same through the UART digitiser
    check(any(t == "START" for t, _ in got), "single clench through the UART frames (A5 5A seq lo hi chk) -> START")
    got = []
    for _ in range(30):
        got += b.step()                                            # EEG continues, EMG stops
    check(any(t == "STOP" and d["src"] == "emg_stale" for t, d in got), "EMG silent > 300 ms -> STOP:src=emg_stale")
    run(0.5)
    # the Wi-Fi digitiser's path: UDP packets -> PC forwarder -> EMGI -> the board's detector
    fwd = EMGForwarder(b.link, port=0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pending.append(burst.copy())
    got, n_pk = [], int(1.5 * FS / 5)
    for k in range(n_pk):
        add = None
        if pending:
            add = pending[0][:5]; pending[0] = pending[0][5:]
            if not len(pending[0]):
                pending.pop(0)
        x = np.round(emg_block(5, add)).astype("<i2")
        tx.sendto(b"EMG1" + struct.pack("<I", k) + x.tobytes(), ("127.0.0.1", fwd.port))
        t_end = time.perf_counter() + 1.0
        while fwd.packets <= k and time.perf_counter() < t_end:
            time.sleep(0.0005)
        got += b.step()
    fwd.close(); tx.close()
    check(fwd.packets == n_pk and fwd.lost == 0 and any(t == "START" for t, _ in got),
          f"single clench through UDP (Wi-Fi digitiser) -> PC forwarder -> START ({fwd.packets} packets)")
    run(0.2)
    b.link.run(False)
    check(b.link.status()["state"] == "LOCKED", "SPACE stop works in EMG mode")


def scenario_stepper(sig, pair):
    print("H. stepper (28BYJ-48 half-steps)")
    cfg = dict(manual=1, flip_pct=0, settle_ms=0, stepper_sps=700, step_deg_x10=900)
    b = Bench(sig, pair, cfg)
    b.step(600); b.link.run(True)
    while not any(t == "STATE" and d["s"] == "MANUAL" for t, d in b.step()):
        pass
    b.link.manual(MANUAL_LEFT)
    b.link.pump()
    seq, times, last, t = [], [], None, 0
    while True:
        b.tr.tick(1); t += 1
        pos, coils = b.tr.motor()
        if coils != last:
            seq.append(coils); times.append(t); last = coils
        if pos == 1024 or t > 100000:
            break
    order = [0x1, 0x3, 0x2, 0x6, 0x4, 0xC, 0x8, 0x9]
    k0 = order.index(seq[0])
    check(all(c == order[(k0 + i) % 8] for i, c in enumerate(seq)), "coil patterns walk the half-step table (left = +)")
    dt = np.diff(times)
    check(dt[0] >= 38 and 13 <= dt[len(dt) // 2] <= 15,
          f"ramp: first step {dt[0] / 10:.1f} ms (250 steps/s), cruise {dt[len(dt) // 2] / 10:.1f} ms (700 steps/s)")
    check(pos == 1024, "90 degrees = 1024 half-steps")
    b.tr.tick(1500)
    check(b.tr.motor()[1] == 0, "coils de-energised 100 ms after the move")


def main():
    em, mm, pair = models()
    sig = load_session(DATA / "eeg_amogh-mi-1_20261204_110827")[0]
    names = [c.electrode for c in load_session(DATA / "eeg_amogh-mi-1_20261204_110827")[3].channels]
    sig = sig[:, [names.index(e) for e in pair["electrodes"]]]
    scenario_mi_loop(sig, em, mm, pair)
    scenario_mi_flips(sig, pair)
    scenario_faults(sig, pair)
    scenario_manual(sig, pair)
    scenario_emg(sig, pair)
    scenario_stepper(sig, pair)
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
