"""Turn trained biopipe EEG models into what the STM32 firmware (BCI_STM32_FRESH/BCI_Pipeline) runs.

* MI: a left / right ``MIModel`` with Riemannian features (tangent space at R; the MCU gets
  R^-1/2) and a linear binary classifier (logreg or LDA: both give P = sigmoid(w.f + b)).
  A two-stage model contributes its left / right stage, as in the PC loop.
* ErrP: an ``ErrPModel`` (xDAWN filters W, class prototypes P, R^-1/2, logistic weights).

Each model becomes a little-endian float32 blob laid out exactly like ``bci_mi_params`` /
``bci_errp_params`` in ``bci_model.h``, uploaded over USB (``core/stm32_link.py``) or compiled in
(``defaults_header``). The model ID is the first 16 hex digits of the .joblib's SHA-256.
``filters_header`` writes the firmware's band-pass coefficients from biopipe's own filter design,
so both sides filter identically.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np

from core.eeg_models import ErrPModel, MIModel, StreamBandpass
from core.eeg_training import ERRP_BAND, ERRP_TMAX, ERRP_TMIN, MI_BAND

FS = 250
N_CH = 8
EP_PRE, EP_LEN = 50, 250
MAGIC_MI, MAGIC_ERRP = b"BMI1", b"BEP1"
MI_SIZE, ERRP_SIZE = 412, 9024
KIND_MI, KIND_ERRP = 1, 2


class ExportError(ValueError):
    pass


def model_id(folder) -> str:
    folder = Path(folder)
    jl = next(folder.glob("*.joblib"), None)
    if jl is None:
        raise ExportError(f"No .joblib in {folder}")
    return hashlib.sha256(jl.read_bytes()).hexdigest()[:16]


def electrodes(meta) -> list:
    return [c.electrode for c in sorted(meta.channels, key=lambda c: c.channel)
            if getattr(c, "role", "data") == "data"]


def _f32(a, n=None) -> bytes:
    a = np.asarray(a, dtype=np.float64).ravel()
    if n is not None and a.size != n:
        raise ExportError(f"expected {n} values, got {a.size}")
    if not np.all(np.isfinite(a)):
        raise ExportError("model contains non-finite values")
    return a.astype("<f4").tobytes()


def _linear(clf, n_feat):
    """(w, b) with P(class column 1) = sigmoid(w.f + b) for a fitted binary linear classifier."""
    coef = getattr(clf, "coef_", None)
    icpt = getattr(clf, "intercept_", None)
    name = type(clf).__name__
    if name not in ("LogisticRegression", "LinearDiscriminantAnalysis") or coef is None:
        raise ExportError(f"The STM32 runs logistic regression or LDA; this model uses {name}.")
    coef, icpt = np.asarray(coef), np.asarray(icpt)
    if coef.shape != (1, n_feat) or icpt.shape != (1,):
        raise ExportError(f"expected a binary classifier on {n_feat} features, got coef {coef.shape}")
    if list(getattr(clf, "classes_", [0, 1])) != [0, 1]:
        raise ExportError("classifier classes must be 0 / 1")
    return coef[0], float(icpt[0])


def export_mi(model, meta) -> dict:
    """-> {"blob", "kind", "classes", "electrodes"}"""
    model = getattr(model, "side", model)                  # two-stage: its left / right stage
    if not isinstance(model, MIModel):
        raise ExportError("Not an MI model.")
    if getattr(model, "features", "riemann") != "riemann":
        raise ExportError("The STM32 runs Riemannian (tangent space) MI features; retrain with "
                          "features = riemann (CSP isn't exported).")
    classes = [c.lower() for c in model.classes]
    if len(classes) != 2 or not any("left" in c for c in classes) or not any("right" in c for c in classes):
        raise ExportError(f"MI model must be left vs right, got {model.classes}")
    if int(getattr(meta, "window_ms", 2000)) != 2000 or int(getattr(meta, "sample_rate", FS)) != FS:
        raise ExportError("The STM32 MI window is 2 s at 250 Hz.")
    w, b = _linear(model.clf, 36)
    iref = np.asarray(model.iref_)
    if iref.shape != (N_CH, N_CH):
        raise ExportError(f"MI reference must be 8 x 8, got {iref.shape}")
    blob = (MAGIC_MI + struct.pack("<I", 1 if "right" in classes[1] else 0)
            + _f32(iref, 64) + _f32(w, 36) + _f32([b], 1))
    assert len(blob) == MI_SIZE
    return {"blob": blob, "kind": KIND_MI, "classes": list(model.classes), "electrodes": electrodes(meta)}


def export_errp(model, meta) -> dict:
    if not isinstance(model, ErrPModel):
        raise ExportError("Not an ErrP model.")
    tmax = float(getattr(model, "tmax", ERRP_TMAX))
    if abs(tmax - 0.8) > 1e-9 or abs(ERRP_TMIN + 0.2) > 1e-9:
        raise ExportError(f"The STM32 ErrP epoch is -0.2..+0.8 s; this model uses tmax = {tmax}.")
    if int(getattr(meta, "sample_rate", FS)) != FS:
        raise ExportError("The STM32 runs at 250 Hz.")
    W, P, iref = np.asarray(model.W_), np.asarray(model.P_), np.asarray(model.iref_)
    if W.shape != (N_CH, 4) or P.shape != (8, EP_LEN) or iref.shape != (12, 12):
        raise ExportError(f"unexpected ErrP shapes W{W.shape} P{P.shape} iref{iref.shape}")
    w, b = _linear(model.clf, 78)
    blob = MAGIC_ERRP + _f32(W, 32) + _f32(P, 2000) + _f32(iref, 144) + _f32(w, 78) + _f32([b], 1)
    assert len(blob) == ERRP_SIZE
    return {"blob": blob, "kind": KIND_ERRP, "electrodes": electrodes(meta)}


def export_pair(mi_model, mi_meta, mi_folder, errp_model, errp_meta, errp_folder) -> dict:
    """Both models for one session. The MCU takes one 8-channel stream, so both must use the same
    electrodes in the same order; returns {"mi", "errp", "electrodes"} with IDs added."""
    out = {}
    if mi_model is not None:
        out["mi"] = export_mi(mi_model, mi_meta)
        out["mi"]["id"] = model_id(mi_folder)
    out["errp"] = export_errp(errp_model, errp_meta)
    out["errp"]["id"] = model_id(errp_folder)
    el = out["errp"]["electrodes"]
    if len(el) != N_CH:
        raise ExportError(f"The STM32 takes 8 EEG channels; the ErrP model has {len(el)}.")
    if "mi" in out and out["mi"]["electrodes"] != el:
        raise ExportError(f"MI and ErrP models use different electrodes / order: "
                          f"{out['mi']['electrodes']} vs {el}")
    out["electrodes"] = el
    return out


def crc32(blob: bytes) -> int:
    return zlib.crc32(blob) & 0xFFFFFFFF


# ---------------- C headers ----------------
def filters_header() -> str:
    """bci_filters.h: the 4th-order Butterworth SOS that biopipe uses for ErrP (1-10 Hz) and MI
    (8-30 Hz) at 250 Hz."""
    sections = {}
    for name, band in (("errp", ERRP_BAND), ("mi", MI_BAND)):
        sections[name] = StreamBandpass(FS, band[0], band[1], N_CH).sos
    n = {s.shape[0] for s in sections.values()}
    assert len(n) == 1
    out = ["/* Generated by biopipe/storage/stm32_export.py (filters_header) from biopipe's own filter",
           " * design (core.eeg_models.StreamBandpass): 4th-order Butterworth, causal, 250 Hz.",
           " * Rows: b0 b1 b2 a0 a1 a2 (a0 = 1). Do not edit by hand. */",
           "#ifndef BCI_FILTERS_H", "#define BCI_FILTERS_H", f"#define BCI_SOS_N {n.pop()}U", ""]
    for name, band in (("errp", ERRP_BAND), ("mi", MI_BAND)):
        sos = sections[name]
        out.append(f"/* {band[0]:g}-{band[1]:g} Hz */")
        rows = ",\n    ".join("{" + ", ".join(repr(float(v)) for v in r) + "}" for r in sos)
        out.append(f"static const double bci_sos_{name}[BCI_SOS_N][6] = {{\n    {rows}\n}};\n")
    out.append("#endif\n")
    return "\n".join(out)


def defaults_header(pair: dict) -> str:
    """bci_model_defaults.h: compiled-in models (build with -DBCI_HAVE_DEFAULT_MODELS)."""
    def words(blob):
        u = np.frombuffer(blob, dtype="<u4")
        return ",\n    ".join(", ".join(f"0x{v:08x}U" for v in u[i:i + 8]) for i in range(0, len(u), 8))
    s = ["/* Generated by biopipe/storage/stm32_export.py. Compiled-in default models; the GUI can",
         " * replace them over USB at any time. */",
         "#ifndef BCI_MODEL_DEFAULTS_H", "#define BCI_MODEL_DEFAULTS_H", '#include "bci_model.h"', ""]
    for key, ctype, name in (("mi", "bci_mi_params", "bci_default_mi"),
                             ("errp", "bci_errp_params", "bci_default_errp")):
        e = pair.get(key)
        s.append(f'#define BCI_DEFAULT_{key.upper()}_ID "{e["id"] if e else "none"}"')
        if e:
            s.append(f"static const union {{ uint32_t w[{len(e['blob']) // 4}]; {ctype} p; }} "
                     f"{name}_u = {{ {{\n    {words(e['blob'])}\n}} }};")
        else:
            s.append(f"static const union {{ uint32_t w[1]; {ctype} p; }} {name}_u = {{ {{0}} }};")
        s.append(f"#define {name} ({name}_u.p)\n")
    s.append("#endif\n")
    return "\n".join(s)
