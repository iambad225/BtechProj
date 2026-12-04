"""Train the EEG paradigms from recorded sessions.

  mi   : left vs right              -> Riemannian tangent space (or CSP) + a pluggable classifier;
                                       rest is not trained (the EMG clench replaces the old
                                       rest-vs-MI gate). ``rest=True`` (kept for the PhysioNet
                                       validation) trains rest / left / right as two stages:
                                       rest vs MI (the gate), then left vs right on MI windows
  errp : error vs correct feedback  -> xDAWN + Riemannian tangent space + logistic regression

Windows/epochs are grouped by trial (recording segment / feedback event) and validated with
**trial-grouped k-fold cross-validation** (whole trials held out per fold, stratified by class
so no trial's windows leak across folds), reporting per-class precision / recall / f1 / support
on the pooled out-of-fold predictions; the final model is then refit on all data.

Filtering is **causal** (``causal_bandpass``): the same forward-only filter the Live / ErrP Live
tabs run over the stream, so live windows and epochs are processed exactly like training ones and
a live decision never has to wait for future samples. Models record ``metrics["filter"]``.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, accuracy_score,
                             precision_recall_fscore_support)

from core.eeg_models import MIModel, TwoStageMI, ErrPModel, causal_bandpass, epoch_signal
from core.quality import check_sessions

MI_BAND = (8.0, 30.0)
ERRP_BAND = (1.0, 10.0)
# epoch around each outcome; each trained model stores its own end (ErrPModel.tmax), and ErrP
# Live cuts that window. (+0.5 s scored the same on the 29 Oct test; +0.8 s kept as default.)
ERRP_TMIN, ERRP_TMAX = -0.2, 0.8


def _segments(labels: List[str]):
    if not labels:
        return
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[start]:
            yield start, i, labels[start]
            start = i
    yield start, len(labels), labels[start]


def _windows(seg: np.ndarray, win: int, step: int):
    return [seg[i:i + win] for i in range(0, seg.shape[0] - win + 1, step)]


# ---------- collection ----------
def collect_mi(sessions, cfg, rest=False):
    """Windows for the MI model.

    Returns (epochs, y, groups, classes) with ``classes`` the two MI labels, e.g.
    ``["mi_left", "mi_right"]``; rest (in older recordings) and 'none' pauses are skipped. With
    ``rest=True`` rest windows are kept and come first (``["rest", "mi_left", "mi_right"]``) for
    the two-stage model's gate.
    """
    mi = [l for l in cfg.labels if l.lower() != "rest"][:2]
    wanted = (["rest"] if rest else []) + mi
    win, step, trans = cfg.window_samples, cfg.step_samples, cfg.transient_samples
    buckets = {c: [] for c in wanted}                 # class -> list of (epoch, trial)
    trial = 0
    for sig, labels in sessions:
        if sig.shape[0] == 0:
            continue
        f = causal_bandpass(sig, cfg.sample_rate, *MI_BAND)     # same causal filter as Live
        for s, e, lab in _segments(labels):
            key = "rest" if lab.lower() == "rest" else lab
            if key not in buckets:
                continue
            seg = f[s + trans:e] if (e - s) > trans else f[s:e]
            wins = _windows(seg, win, step)
            for w in wins:
                buckets[key].append((w, trial))
            if wins:
                trial += 1
    classes = [c for c in wanted if buckets[c]]        # keep present classes, rest first
    epochs, y, groups = [], [], []
    for i, c in enumerate(classes):
        for w, tr in buckets[c]:
            epochs.append(w); y.append(i); groups.append(tr)
    return epochs, np.array(y), np.array(groups), classes


def collect_errp(sessions, cfg):
    epochs, y, groups = [], [], []
    trial = 0
    for sig, labels in sessions:
        if sig.shape[0] == 0:
            continue
        f = causal_bandpass(sig, cfg.sample_rate, *ERRP_BAND)   # same causal filter as ErrP Live
        onsets, tags = [], []
        i = 0
        while i < len(labels):
            lab = labels[i]
            if lab in ("error", "correct"):
                onsets.append(i); tags.append(lab)
                while i < len(labels) and labels[i] == lab:
                    i += 1
            else:
                i += 1
        eps = epoch_signal(f, cfg.sample_rate, onsets, ERRP_TMIN, ERRP_TMAX,
                           baseline=(ERRP_TMIN, 0.0))
        # epoch_signal skips out-of-range onsets; align tags by re-running the range check
        valid_tags = []
        a, b = int(round(ERRP_TMIN * cfg.sample_rate)), int(round(ERRP_TMAX * cfg.sample_rate))
        for o, tg in zip(onsets, tags):
            if o + a >= 0 and o + b <= f.shape[0]:
                valid_tags.append(tg)
        for ep, tg in zip(eps, valid_tags):
            epochs.append(ep); y.append(1 if tg == "error" else 0); groups.append(trial); trial += 1
    return epochs, np.array(y), np.array(groups)


# ---------- cross-validation ----------
def _class_report(y_true, y_pred, classes) -> dict:
    """Per-class precision / recall / f1 / support (as a dict keyed by class name)."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0)
    return {classes[i]: {"precision": round(float(p[i]), 3), "recall": round(float(r[i]), 3),
                         "f1": round(float(f[i]), 3), "support": int(s[i])}
            for i in range(len(classes))}


def _grouped_cv(make_model, epochs, y, groups, n_classes, max_folds=5):
    """Trial-grouped, class-stratified k-fold CV. Returns pooled out-of-fold (y_true, y_pred),
    the per-fold balanced accuracies, and the fold count k; None if there aren't enough trials."""
    y = np.asarray(y); groups = np.asarray(groups)
    per_class_groups = [len(np.unique(groups[y == c])) for c in range(n_classes)]
    k = min(max_folds, min(per_class_groups)) if per_class_groups else 0
    if k < 2:
        return None
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    except Exception:                              # older sklearn: unstratified grouped folds
        from sklearn.model_selection import GroupKFold
        splitter = GroupKFold(n_splits=k)
    yt, yp, fold_acc = [], [], []
    for tr, te in splitter.split(np.zeros(len(y)), y, groups):
        if len(np.unique(y[tr])) < n_classes:      # need all classes present to train a fold
            continue
        m = make_model().fit([epochs[i] for i in tr], y[tr])
        Xte = [epochs[i] for i in te]
        pred = m.predict(Xte) if hasattr(m, "predict") else m.predict_proba(Xte).argmax(1)
        yt.append(y[te]); yp.append(pred)
        fold_acc.append(balanced_accuracy_score(y[te], pred))
    if not fold_acc:
        return None
    return np.concatenate(yt), np.concatenate(yp), fold_acc, k


def _cv_metrics(cv, classes) -> dict:
    if cv is None:
        return {"balanced_accuracy": None, "cv_folds": 0, "per_class": {},
                "note": "too few trials for cross-validation - record more trials"}
    yt, yp, fold_acc, k = cv
    rep = _class_report(yt, yp, classes)
    return {
        "balanced_accuracy": round(float(np.mean(fold_acc)), 3),
        "balanced_accuracy_std": round(float(np.std(fold_acc)), 3),
        "cv_accuracy": round(float(accuracy_score(yt, yp)), 3),
        "macro_f1": round(float(np.mean([v["f1"] for v in rep.values()])), 3),
        "cv_folds": k,
        "per_class": rep,
    }


# ---------- trainers ----------
def train_mi(sessions, cfg, rest=False) -> Tuple[MIModel, dict]:
    """Left vs right -> one binary MIModel (what the app trains: rest is ignored).

    With ``rest=True`` and rest in the data -> TwoStageMI (gate, then side): each stage gets its
    own grouped CV (the gate on all windows, the side on MI windows only), and the whole cascade
    is scored on rest / left / right as well.
    """
    epochs, y, groups, classes = collect_mi(sessions, cfg, rest=rest)
    clf = getattr(cfg, "model_type", "logreg") or "logreg"
    feats = getattr(cfg, "mi_features", "riemann") or "riemann"
    if len(classes) < 2:
        raise ValueError("Need both MI classes (e.g. mi_left and mi_right) in the recordings.")
    if len(epochs) < 12 or len(np.unique(y)) < len(classes):
        raise ValueError(f"Not enough MI data ({len(epochs)} windows over classes {classes}). "
                         "Record both hands with more reps.")
    metrics = {"paradigm": "mi", "classes": classes, "classifier": clf, "features": feats,
               "filter": "causal", "n_windows": len(epochs),
               "n_trials": int(len(np.unique(groups)))}
    if len(classes) == 3:
        make = lambda: TwoStageMI(classes, clf, feats)
        y1, mi = (y > 0).astype(int), np.flatnonzero(y > 0)
        gate_cv = _grouped_cv(lambda: MIModel(["rest", "mi"], clf, feats), epochs, y1, groups, 2)
        side_cv = _grouped_cv(lambda: MIModel(classes[1:], clf, feats),
                              [epochs[i] for i in mi], y[mi] - 1, groups[mi], 2)
        metrics["method"] = "two-stage"
        metrics["stages"] = {
            "gate": {"classes": ["rest", "mi"], **_cv_metrics(gate_cv, ["rest", "mi"])},
            "side": {"classes": classes[1:], **_cv_metrics(side_cv, classes[1:])},
        }
    else:
        make = lambda: MIModel(classes, clf, feats)
        metrics["method"] = "single-stage"
    metrics.update(_cv_metrics(_grouped_cv(make, epochs, y, groups, len(classes)), classes))
    model = make().fit(epochs, y)                         # final model on all data
    return model, metrics


def train_errp(sessions, cfg) -> Tuple[ErrPModel, dict]:
    epochs, y, groups = collect_errp(sessions, cfg)
    if len(epochs) < 20 or len(np.unique(y)) < 2:
        raise ValueError(f"Not enough ErrP epochs ({len(epochs)}) with both error and correct.")
    classes = ["correct", "error"]
    cv = _grouped_cv(lambda: ErrPModel(tmax=ERRP_TMAX), epochs, y, groups, 2)
    metrics = {"paradigm": "errp", "classes": classes, "filter": "causal",
               "method": ErrPModel.method, "epoch_s": [ERRP_TMIN, ERRP_TMAX], "n_epochs": len(epochs),
               "n_errors": int(np.sum(y == 1)), "n_trials": int(len(np.unique(groups)))}
    metrics.update(_cv_metrics(cv, classes))
    model = ErrPModel(tmax=ERRP_TMAX).fit(epochs, y)      # final model on all data
    return model, metrics


def train_paradigm(paradigm, sessions, cfg, session_names=None):
    # dead (railed/flat) channels make CSP's covariance singular; fail with the real cause
    check_sessions(sessions, cfg.electrode_names, session_names)
    if paradigm == "mi":
        return train_mi(sessions, cfg)
    if paradigm == "errp":
        return train_errp(sessions, cfg)
    raise ValueError(f"Unknown EEG paradigm: {paradigm}")
