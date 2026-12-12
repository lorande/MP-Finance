import numpy as np

def block_indices(n, blk, rng):
    nb = max(1, n // blk)
    return np.concatenate([np.arange(j * blk, (j + 1) * blk) for j in rng.integers(0, nb, nb)])

def standardize_rolling(w, L=26, min_obs=8):
    s = np.array([w[max(0, i - L):i].std(0) if i >= min_obs else np.full(w.shape[1], np.nan) for i in range(len(w))])
    u = w / s
    return u[np.isfinite(u).all(1)]

def angle(a, b):
    c = abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(min(1.0, c))))

def sigma(Z, per_year):
    """Annualized std of changes (bp/yr), complete rows only."""
    d = np.diff(Z, axis=0); d = d[np.isfinite(d).all(1)]
    return d.std(0) * np.sqrt(per_year)
