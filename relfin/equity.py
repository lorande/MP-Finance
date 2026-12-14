"""Equity industry portfolios (Kenneth French Data Library) and the contraction of correlation distances.

Raw files: data/raw/french/*.zip exactly as downloaded (see data/README.md). Returns are value-weighted
daily returns in percent; -99.99 / -999 mark missing values. The market return is Mkt-RF + RF."""
import io, os, zipfile, datetime as dt
import numpy as np
from scipy.optimize import minimize_scalar
from . import data

FRENCH = {'factors': 'F-F_Research_Data_Factors_daily_CSV.zip', 5: '5_Industry_Portfolios_daily_CSV.zip',
          12: '12_Industry_Portfolios_daily_CSV.zip', 17: '17_Industry_Portfolios_daily_CSV.zip',
          30: '30_Industry_Portfolios_daily_CSV.zip', 49: '49_Industry_Portfolios_daily_CSV.zip'}
LEVELS = [5, 12, 17, 30, 49]

def _first_table(text):
    L = text.splitlines(); i = 0
    while i < len(L) and not L[i].startswith(','):
        i += 1
    hdr = [h.strip() for h in L[i].split(',')[1:]]; D, V = [], []
    for l in L[i + 1:]:
        a = l.strip().split(',')
        if len(a) < 2 or not (len(a[0]) == 8 and a[0].isdigit()):
            break
        D.append(dt.date(int(a[0][:4]), int(a[0][4:6]), int(a[0][6:]))); V.append([float(x) for x in a[1:]])
    V = np.array(V); V[V <= -99.99] = np.nan
    return hdr, np.array(D), V / 100.0

def load_french(key):
    with zipfile.ZipFile(os.path.join(data.RAW, 'french', FRENCH[key])) as z:
        txt = z.read(z.namelist()[0]).decode('latin-1')
    return _first_table(txt)

class Panel:
    """Daily market return and industry returns at every level, on common dates."""
    def __init__(self):
        h, D, F = load_french('factors'); self.dates = D
        self.mkt = F[:, h.index('Mkt-RF')] + F[:, h.index('RF')]
        self.ind, self.names = {}, {}
        for L in LEVELS:
            hh, DD, V = load_french(L); assert len(DD) == len(D) and (DD == D).all()
            self.ind[L], self.names[L] = V, hh

def quarters(dates):
    """Index arrays of calendar quarters."""
    q = np.array([d.year * 4 + (d.month - 1) // 3 for d in dates]); out = []
    for k in np.unique(q):
        out.append(np.where(q == k)[0])
    return out

def window_stats(R, m, min_days=50):
    """Correlation matrix of the complete columns of R, annualized market vol, equal-weight index stats."""
    ok = np.isfinite(R).all(0); R = R[:, ok]
    if len(R) < min_days or R.shape[1] < 3:
        return None
    C = np.corrcoef(R.T); ew = R.mean(1)
    disp = np.mean((R - ew[:, None]).var(0))
    return dict(C=C, cols=ok, sig_m=m.std() * np.sqrt(252), sig_ew=ew.std() * np.sqrt(252), disp=disp * 252, var_mean=R.var(0).mean() * 252)

# ---- one-parameter models for the correlation matrix of a window, given a reference matrix C0
def fit_contraction(C, C0):
    """1 - rho = s^2 (1 - rho0): least squares in 1 - rho over the upper triangle."""
    iu = np.triu_indices_from(C, 1); y, y0 = 1 - C[iu], 1 - C0[iu]
    s2 = (y @ y0) / (y0 @ y0); return s2, np.sqrt(np.mean((y - s2 * y0) ** 2))

def pred_contraction(C0, s2):
    P = 1 - s2 * (1 - C0); np.fill_diagonal(P, 1); return P

def pred_shift(C0, c):
    P = C0 + c; np.fill_diagonal(P, 1); return P

def fit_shift(C, C0):
    iu = np.triu_indices_from(C, 1); c = np.mean(C[iu] - C0[iu]); return c, np.sqrt(np.mean((C[iu] - C0[iu] - c) ** 2))

def pred_beta(b, e, v):
    """Constant betas b and idiosyncratic variances e (Forbes-Rigobon): correlation for market variance v."""
    tot = b ** 2 * v + e; P = np.outer(b, b) * v / np.sqrt(np.outer(tot, tot)); np.fill_diagonal(P, 1); return P

def fit_beta(C, b, e):
    iu = np.triu_indices_from(C, 1)
    f = lambda lv: np.mean((C[iu] - pred_beta(b, e, np.exp(lv))[iu]) ** 2)
    r = minimize_scalar(f, bounds=(-16, 2), method='bounded'); return np.exp(r.x), np.sqrt(r.fun)

def rmse(C, P):
    iu = np.triu_indices_from(C, 1); return float(np.sqrt(np.mean((C[iu] - P[iu]) ** 2)))

def n_eff(C):
    l = np.linalg.eigvalsh(C); return float(l.sum() ** 2 / (l ** 2).sum())

def nearest_corr(P, eps=1e-8):
    """Spectral correction and renormalization: negative eigenvalues set to eps, M rebuilt, D^{-1/2} M D^{-1/2} with D = diag(M).
    Returns P unchanged if already valid. Not the nearest correlation matrix."""
    w, V = np.linalg.eigh((P + P.T) / 2)
    if w[0] >= -1e-12:
        return P
    M = (V * np.maximum(w, eps)) @ V.T; d = np.sqrt(np.diag(M)); M = M / np.outer(d, d); np.fill_diagonal(M, 1); return M
