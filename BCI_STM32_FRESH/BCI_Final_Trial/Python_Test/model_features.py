"""Exact feature calculations used by the supplied saved ErrPModel.
Derived from uploaded core/eeg_models.py (causal filter, xDAWN prototypes,
Ledoit-Wolf covariance, Riemannian tangent mapping). Float64 PC features
are downcast to float32 when transferred to STM32.
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.linalg import eigh
from sklearn.covariance import ledoit_wolf
from pathlib import Path

HERE = Path(__file__).resolve().parent
with np.load(HERE / 'errp_model.npz') as Z:
    W = np.array(Z['W'], dtype=float)
    P = np.array(Z['P'], dtype=float)
    IREF = np.array(Z['iref'], dtype=float)
    WEIGHTS = np.array(Z['weights'], dtype=float)
    BIAS = float(Z['bias'])
assert (W.shape, P.shape, IREF.shape, WEIGHTS.shape) == ((8,4),(8,250),(12,12),(78,))

class CausalFilter:
    def __init__(self, fs=250):
        self.sos = butter(4, [1 / (fs/2), 10 / (fs/2)], btype='band', output='sos')
        self.zi = None
    def process(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) == 0:
            return np.empty((0,8))
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos)[:, :, None] * x[0][None,None,:]
        out, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        return out

def feature_from_filtered_epoch(epoch):
    e = np.asarray(epoch, dtype=float)
    if e.shape != (250, 8):
        raise ValueError(f'Expected (250,8), got {e.shape}')
    # Training's epoch_signal() applies per-channel pre-event baseline correction.
    e = e - e[:50].mean(axis=0, keepdims=True)
    stacked = np.vstack([P, (e @ W).T]).T   # (250,12)
    C = ledoit_wolf(stacked)[0]
    d, V = eigh(IREF @ C @ IREF)
    logC = (V * np.log(np.maximum(d, 1e-12))) @ V.T
    iu = np.triu_indices(12)
    vec = logC[iu] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return vec

def pc_probability(feat):
    z = float(np.dot(WEIGHTS, np.asarray(feat, dtype=float)) + BIAS)
    if z >= 0:
        return 1.0/(1.0+np.exp(-z))
    ez = np.exp(z)
    return float(ez/(1.0+ez))
