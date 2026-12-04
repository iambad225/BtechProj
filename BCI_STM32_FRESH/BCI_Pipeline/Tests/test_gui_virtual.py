"""GUI check of Live -> "MI + ErrP on the STM32" with the virtual STM32 and a REAL recording replayed
in real time as the EEG source. The Tk window stays withdrawn; key presses are the view's own
handlers called directly. Nothing is written to biopipe/data (recording and run log redirected).

    python Tests/test_gui_virtual.py          (~70 s)
"""
from __future__ import annotations

import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIOPIPE = HERE.parents[2] / "biopipe"
sys.path.insert(0, str(BIOPIPE))
import os                                                                    # noqa: E402
os.chdir(BIOPIPE)

import gui.eeg_tab as ET                                                     # noqa: E402
import gui.stm32_view as SV                                                  # noqa: E402
from core.eeg_models import causal_bandpass, epoch_signal                    # noqa: E402
from core.eeg_training import ERRP_BAND, ERRP_TMAX, ERRP_TMIN               # noqa: E402
from storage.models import load_model                                       # noqa: E402
from storage.recordings import load_session                                 # noqa: E402

REC = BIOPIPE / "data" / "training" / "eeg_amogh-mi-1_20261204_110827"
FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


class Replay:
    """A real recording played back at 250 Hz in the stream's channel order."""

    def __init__(self, cfg):
        sig, _, _, meta = load_session(REC)
        names = [c.electrode for c in sorted(meta.channels, key=lambda c: c.channel)]
        self.sig = sig[:, [names.index(n) for n in cfg.electrode_names]]
        self.pos, self.t0 = 0, None

    def start(self):
        self.t0 = time.perf_counter()

    def stop(self):
        pass

    def get_data(self):
        due = min(self.sig.shape[0], int((time.perf_counter() - self.t0) * 250))
        out = self.sig[self.pos:due]
        self.pos = due
        return out.copy()


class Ev:
    def __init__(self, w):
        self.widget = w


def pump(root, seconds, until=None):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        root.update()
        if until and until():
            return True
        time.sleep(0.005)
    return False


def main():
    out_dir = Path(tempfile.mkdtemp(prefix="stm32_gui_"))
    SV.RUNS = out_dir
    saved = []
    SV.recordings.save_recording = lambda cfg, sig, labels, description="", training=True: (
        saved.append((cfg, sig, labels)) or out_dir / "rec")
    for mod in (ET.messagebox, SV.messagebox):
        mod.showerror = mod.showinfo = lambda *a, **k: print("  dialog:", a)
    sources = []
    ET.create_source = lambda cfg: sources.append(Replay(cfg)) or sources[-1]

    root = tk.Tk(); root.withdraw()
    tab = ET.EEGTab(root)
    tab._nb.select(tab.t_live); root.update()           # the Live tab, as the user would
    tab.v_live_mode.set("stm"); tab._live_mode()
    v = tab.stm_view
    v.port.set(SV.VIRTUAL[0]); v._toggle_connect()
    check(v.link is not None and "PIPE1" in v.ver.cget("text"), f"connected: {v.ver.cget('text')}")
    v.mi.set("amogh_mi_1st_trial_bal0.64"); v.errp.set("Amogh_cursor_bal0.84")

    print("MI mode, SPACE start / stop")
    v._toggle_arm()
    check(v.armed and tab.engine.mode == "stm", "armed: models uploaded, engine forwarding")
    check(v._pair["errp"]["id"] in v.mod_lbl.cget("text") and v._pair["mi"]["id"] in v.mod_lbl.cget("text"),
          f"board reports the uploaded model IDs ({v.mod_lbl.cget('text')})")
    pump(root, 0.5)
    v._space(Ev(v.cv))
    pump(root, 26)
    v._space(Ev(v.cv))
    pump(root, 1.0)
    done = [t for t in v._trials if t["verdict"]]
    check(len(done) >= 3, f"{len(done)} cycles with a verdict in 26 s")
    check(v.mcu_state == "LOCKED", "SPACE stopped the board's loop")
    log = list(v.log.get(0, "end"))
    check(not any("EVENT" in s for s in log), "every feedback index accepted by the board")
    g0 = tab.engine._stm["g0"]
    sig = sources[-1].sig[g0:]
    em = load_model(BIOPIPE / "models" / "Amogh_cursor_bal0.84")[0]
    f = causal_bandpass(sig[:, tab.engine._stm["cols"]], 250, *ERRP_BAND)
    dps = []
    for t in done:
        if t["p_err"] is not None:
            ep = epoch_signal(f, 250, [t["ev_idx"]], ERRP_TMIN, ERRP_TMAX, baseline=(ERRP_TMIN, 0.0))[0]
            dps.append(abs(t["p_err"] - float(em.proba_error([ep])[0])))
    check(dps and max(dps) < 2e-3, f"board P(error) = biopipe on the same epoch (max |d| {max(dps):.1e})")
    check(not v.v_flip.get() and all(t["flip"] == 0 and t["side"] == t["intended"] for t in done),
          "'add deliberate wrong moves' is off by default: every move follows MI")
    lag = [t["ev_idx"] - t["move_idx"] for t in done]
    print(f"        feedback onset - board's move index: {min(lag)}..{max(lag)} samples "
          f"({min(lag) * 4}..{max(lag) * 4} ms: stream + display latency)")
    v._toggle_arm()

    print("Key mode (fallback), deliberate wrong moves on (30 %), recording")
    v.v_mode.set("manual"); v.v_rec.set(True); v.v_flip.set(True); v._flip_changed()
    v._toggle_arm(); pump(root, 0.5)
    v._space(Ev(v.cv))
    rng = np.random.default_rng(0)
    for _ in range(10):
        if pump(root, 6, until=lambda: v.mcu_state == "MANUAL"):
            v._arrow(Ev(v.cv), 1 + int(rng.random() < 0.5))
            pump(root, 0.3)
    pump(root, 3)
    v._space(Ev(v.cv)); pump(root, 0.5)
    keys = [t for t in v._trials if t["verdict"]]
    v._toggle_arm()
    check(len(keys) >= 8, f"{len(keys)} key moves scored, {sum(t['flip'] for t in keys)} deliberate errors")
    check(all((t["side"] != t["intended"]) == bool(t["flip"]) for t in keys),
          "a deliberate error moves against the key, every other move with it")
    check(saved and sum(l != "none" for l in saved[-1][2]) == len(keys)
          and sum(l == "error" for l in saved[-1][2]) == sum(t["flip"] for t in keys),
          "recording saved: 'error' at each deliberate error, 'correct' at the rest (redirected)")
    if saved:
        cfg, s, labels = saved[-1]
        check(cfg.paradigm == "errp" and s.shape[1] == len(tab.cfg.electrode_names),
              f"ErrP-format recording, {s.shape[0]} samples x {s.shape[1]} channels")
    runs = sorted(out_dir.glob("stm32_*.csv"))
    check(len(runs) == 2 and len(runs[-1].read_text().splitlines()) == len(keys) + 2,
          "one per-cycle CSV per armed session")

    print("EMG mode without EMG")
    v.v_mode.set("mi"); v.v_flip.set(False); v._flip_changed(); v.v_src.set("emg"); v._src_changed()
    v._toggle_arm(); pump(root, 0.5)
    v._space(Ev(v.cv)); pump(root, 1.0)
    check(v.mcu_state == "LOCKED" and "EMG mode" in v.status.cget("text"),
          "SPACE does not start in EMG mode (status explains)")
    v._toggle_arm()
    v.disconnect()
    tab.stop()
    root.destroy()
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
