"""Bridge kernel between maturities: rho_ij = sech^Delta(|zeta_i - zeta_j|), with Delta = 1/2."""
import numpy as np
from scipy.optimize import minimize_scalar
from .clock import zeta_dist

def kernel(T, tau_c, delta=0.5):
    return np.cosh(zeta_dist(T, tau_c)) ** (-delta)

def upper(M):
    iu = np.triu_indices(M.shape[0], 1)
    return M[iu]

def rmse(K, C, mask=None):
    k, c = upper(K), upper(C)
    if mask is not None:
        k, c = k[mask], c[mask]
    return float(np.sqrt(np.mean((k - c) ** 2)))

def fit_delta(C, X, lo=0.01, hi=6.0, mask=None):
    x, c = upper(X), upper(C)
    if mask is not None:
        x, c = x[mask], c[mask]
    return float(minimize_scalar(lambda q: np.mean((np.cosh(x) ** -q - c) ** 2), bounds=(lo, hi), method='bounded').x)

def logT_dist(T):
    z = 0.5 * np.log(np.asarray(T, float))
    return np.abs(z[:, None] - z[None, :])

def pair_masks(T):
    iu = np.triu_indices(len(T), 1)
    short = np.array([T[i] <= 1 and T[j] <= 1 for i, j in zip(*iu)])
    long_ = np.array([T[i] >= 2 and T[j] >= 2 for i, j in zip(*iu)])
    adjacent = np.array([j == i + 1 for i, j in zip(*iu)])
    return dict(short=short, long=long_, mixed=~short & ~long_, adjacent=adjacent)
