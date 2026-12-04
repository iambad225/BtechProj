"""Parity on REAL recordings: the firmware's decoders (compiled for the PC, fed the same bytes the
board gets) against biopipe's Python models.

* filters: the MCU's 1-10 Hz and 8-30 Hz outputs vs biopipe's causal_bandpass
* ErrP: every feedback event of the ErrP cursor recordings, scored by the MCU (TERR) and by
  ErrPModel.proba_error on the same epoch
* MI: 2 s windows every 0.5 s of the MI recording, MCU (TMI0) vs MIModel.predict_proba

Both builds: f64 (double maths) and f32 (single precision, the Cortex-M4 FPU).

    python Tests/test_parity_real.py [--errp MODEL] [--mi MODEL] [--quick]
"""
from __future__ import annotations

import argparse
import json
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
                             ppm, hexf)
from storage.models import load_model                                       # noqa: E402
from storage.recordings import load_session                                 # noqa: E402
from storage import stm32_export as X                                       # noqa: E402

DATA = BIOPIPE / "data" / "training"
MODELS = BIOPIPE / "models"
FS = 250
PRE, POST = 50, 200
BLOCK = 32


def columns(rec_meta, electrodes):
    names = [c.electrode for c in sorted(rec_meta.channels, key=lambda c: c.channel)]
    return [names.index(e) for e in electrodes]


def errp_onsets(labels):
    out, i = [], 0
    while i < len(labels):
        lab = labels[i]
        if lab in ("error", "correct"):
            out.append((i, lab))
            while i < len(labels) and labels[i] == lab:
                i += 1
        else:
            i += 1
    return out


class Replay:
    """Streams a recording into the virtual MCU in 32-sample frames, as the GUI does."""

    def __init__(self, link, tr, sig):
        self.link, self.tr, self.sig, self.n = link, tr, sig, 0
        link.reset()

    def advance_to(self, count):
        while self.n < min(count, self.sig.shape[0]):
            k = min(BLOCK, count - self.n)
            self.link.send_eeg(self.n, self.sig[self.n:self.n + k])
            self.n += k
            self.tr.set_ms(self.n * 4)


def make_link(precision):
    tr = HostTransport(precision, real_clock=False)
    return STM32Link(tr), tr


def upload(link, pair):
    for key, kind in (("mi", KIND_MI), ("errp", KIND_ERRP)):
        if key in pair:
            r = link.upload_model(kind, pair[key]["blob"], pair[key]["id"])
    ids = link.model_ids()
    assert ids["errp"] == pair["errp"]["id"], ids
    if "mi" in pair:
        assert ids["mi"] == pair["mi"]["id"], ids
    return r


def check_filters(links, sig, n_check=40):
    f_ref = {0: causal_bandpass(sig, FS, *ERRP_BAND), 1: causal_bandpass(sig, FS, *MI_BAND)}
    idx = np.linspace(600, sig.shape[0] - 1, n_check).astype(int)
    out = {}
    for prec, (link, tr) in links.items():
        rp = Replay(link, tr, sig)
        res = {0: [], 1: []}
        for i in idx:
            rp.advance_to(i + 1)
            for b in (0, 1):
                res[b].append(link.filtered(int(i), b) - f_ref[b][i])
        out[prec] = {}
        for b, name in ((0, "errp_1-10Hz"), (1, "mi_8-30Hz")):
            d = np.abs(np.array(res[b]))
            rms = float(np.sqrt(np.mean(f_ref[b][600:] ** 2)))
            out[prec][name] = {"max_abs_uV": float(d.max()), "signal_rms_uV": rms,
                               "max_rel_to_rms": float(d.max() / rms)}
    return out


def check_errp(links, model, cols, files):
    rows = {p: [] for p in links}
    ref_all, labs = [], []
    feat_err = {p: [] for p in links}
    for folder in files:
        sig, labels, _, meta = load_session(folder)
        sig = sig[:, columns(meta, cols)]
        ons = [(o, l) for o, l in errp_onsets(labels) if o - PRE >= 0 and o + POST <= sig.shape[0]]
        f = causal_bandpass(sig, FS, *ERRP_BAND)
        eps = epoch_signal(f, FS, [o for o, _ in ons], ERRP_TMIN, ERRP_TMAX, baseline=(ERRP_TMIN, 0.0))
        ref = model.proba_error(eps)
        ref_feat = model._tangent(model._covs(np.asarray(eps)))
        ref_all += list(ref); labs += [l for _, l in ons]
        for prec, (link, tr) in links.items():
            rp = Replay(link, tr, sig)
            for k, (o, _) in enumerate(ons):
                rp.advance_to(o + POST)
                d = link.test_errp(o)
                rows[prec].append((hexf(d["h"]), int(d["us"])))
                feat_err[prec].append(float(np.max(np.abs(link.features(0) - ref_feat[k]))))
    ref_all = np.array(ref_all)
    out = {"n_events": len(ref_all), "n_error": labs.count("error"), "files": [Path(f).name for f in files]}
    for prec, r in rows.items():
        p = np.array([a for a, _ in r])
        out[prec] = {"max_abs_dP": float(np.max(np.abs(p - ref_all))),
                     "mean_abs_dP": float(np.mean(np.abs(p - ref_all))),
                     "decision_agree_at_0.5": float(np.mean((p >= 0.5) == (ref_all >= 0.5))),
                     "max_feature_err": float(np.max(feat_err[prec])),
                     "host_us_median": float(np.median([u for _, u in r]))}
    return out


def check_mi(links, model, cols, folder, step=125):
    sig, labels, _, meta = load_session(folder)
    sig = sig[:, columns(meta, cols)]
    f = causal_bandpass(sig, FS, *MI_BAND)
    ends = list(range(500, sig.shape[0] + 1, step))
    side = getattr(model, "side", model)
    ref = side.predict_proba([f[e - 500:e] for e in ends])
    right = 1 if "right" in side.classes[1].lower() else 0
    ref_pr = ref[:, 1] if right else ref[:, 0]
    ref_feat = side._transform([f[e - 500:e] for e in ends[:20]])
    out = {"n_windows": len(ends), "file": Path(folder).name}
    for prec, (link, tr) in links.items():
        rp = Replay(link, tr, sig)
        pr, us, fe = [], [], []
        for k, e in enumerate(ends):
            rp.advance_to(e)
            d = link.test_mi(e)
            pr.append(hexf(d["h"]))                           # h = P(right), unrounded
            us.append(int(d["us"]))
            if k < 20:
                fe.append(float(np.max(np.abs(link.features(1) - ref_feat[k]))))
        pr = np.array(pr)
        out[prec] = {"max_abs_dP": float(np.max(np.abs(pr - ref_pr))),
                     "mean_abs_dP": float(np.mean(np.abs(pr - ref_pr))),
                     "side_agree": float(np.mean((pr > 0.5) == (ref_pr > 0.5))),
                     "max_feature_err": float(max(fe)),
                     "host_us_median": float(np.median(us))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--errp", default="Amogh_cursor_bal0.84")
    ap.add_argument("--mi", default="amogh_mi_1st_trial_bal0.64")
    ap.add_argument("--mi-rec", default="eeg_amogh-mi-1_20261204_110827")
    ap.add_argument("--quick", action="store_true", help="two ErrP recordings only")
    a = ap.parse_args()

    em, emeta = load_model(MODELS / a.errp)
    mm, mmeta = load_model(MODELS / a.mi)
    pair = X.export_pair(mm, mmeta, MODELS / a.mi, em, emeta, MODELS / a.errp)
    cols = pair["electrodes"]
    links = {p: make_link(p) for p in ("f64", "f32")}
    for link, _ in links.values():
        upload(link, pair)
        print(link.version())

    t0 = time.time()
    res = {"errp_model": a.errp, "mi_model": a.mi, "electrodes": cols}
    files = sorted(DATA.glob("eeg_amogh-errp-trial-*-cursor_*"))
    if a.quick:
        files = files[:2]
    mi_sig = load_session(DATA / a.mi_rec)[0]
    res["filters"] = check_filters(links, mi_sig)
    res["errp"] = check_errp(links, em, cols, files)
    res["mi"] = check_mi(links, mm, cols, DATA / a.mi_rec)
    res["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=2))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "parity_real.json").write_text(json.dumps(res, indent=2))

    ok = all(res["errp"][p]["max_abs_dP"] < 1e-3 and res["mi"][p]["max_abs_dP"] < 1e-3 for p in ("f64",))
    print("PASS" if ok else "FAIL (f64 should match biopipe to < 1e-3)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
