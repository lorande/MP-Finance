"""E21 (paper 3). Which one-parameter change of the correlation matrix describes a high- or low-volatility quarter?
Reference matrix C0: correlations of daily returns over the previous 40 quarters (ten years).
Models, each with one free parameter per quarter:
  contraction  1 - rho = s^2 (1 - rho0)                         (common contraction of distances)
  beta         constant betas and idiosyncratic variances, free market variance (Forbes-Rigobon)
  shift        rho = rho0 + c                                       (common additive shift)
In sample: parameter fitted to the quarter. Ex ante (conditional on the quarter's realized market vol only):
  contraction  ln s^2 = a + b ln sigma_m, fitted on the previous 40 quarters
  beta         betas and residual variances from the previous ten years, market variance = realized
  shift        c = a + b ln sigma_m, fitted on the previous 40 quarters
  static       C0; previous quarter's matrix.
RMSE over the upper triangle; 95% circular block bootstrap (8-quarter blocks) for mean differences."""
from _common import *
from relfin import equity
rng = np.random.default_rng(21)
pan = equity.Panel(); Q = [q for q in equity.quarters(pan.dates) if len(q) >= 50]
out = {}
for L in [5, 12, 17, 30, 49]:
    V = pan.ind[L]; full = np.isfinite(V).all(0); V = V[:, full]
    Cq = [np.corrcoef(V[q].T) for q in Q]; lsig = np.array([np.log(pan.mkt[q].std() * np.sqrt(252)) for q in Q])
    iu = np.triu_indices(V.shape[1], 1); rec = []
    for w in range(40, len(Q)):
        past = np.concatenate(Q[w - 40:w]); C0 = np.corrcoef(V[past].T); C = Cq[w]
        m = pan.mkt[past]; b = np.array([np.cov(V[past][:, i], m)[0, 1] / m.var() for i in range(V.shape[1])])
        e = np.array([np.var(V[past][:, i] - b[i] * m) for i in range(V.shape[1])])
        # in sample
        s2, ea = equity.fit_contraction(C, C0); vb, eb = equity.fit_beta(C, b, e); c, ec = equity.fit_shift(C, C0)
        # ex ante laws from the past 40 quarters (each past quarter fitted against the same C0)
        ps = [equity.fit_contraction(Cq[k], C0)[0] for k in range(w - 40, w)]; pc = [equity.fit_shift(Cq[k], C0)[0] for k in range(w - 40, w)]
        xa = lsig[w - 40:w]; As = np.polyfit(xa, np.log(np.clip(ps, 1e-3, None)), 1); Ac = np.polyfit(xa, pc, 1)
        pa = equity.rmse(C, equity.pred_contraction(C0, np.exp(np.polyval(As, lsig[w]))))
        pb = equity.rmse(C, equity.pred_beta(b, e, (np.exp(lsig[w]) ** 2) / 252))
        pcs = equity.rmse(C, equity.pred_shift(C0, np.polyval(Ac, lsig[w])))
        rec.append((ea, eb, ec, pa, pb, pcs, equity.rmse(C, C0), equity.rmse(C, Cq[w - 1])))
    A = np.array(rec); n = len(A)
    def ci(d):
        B = []
        for _ in range(2000):
            st = rng.integers(0, n, int(np.ceil(n / 8))); i = np.concatenate([np.arange(k, k + 8) % n for k in st])[:n]; B.append(d[i].mean())
        return [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))]
    names = ['contraction', 'beta', 'shift']
    o = dict(n_quarters=n, in_sample={k: float(np.mean(A[:, j])) for j, k in enumerate(names)},
             ex_ante={k: float(np.mean(A[:, 3 + j])) for j, k in enumerate(names)} | dict(static=float(A[:, 6].mean()), previous=float(A[:, 7].mean())),
             wins_in={k: float(np.mean(A[:, 0] < A[:, j])) for j, k in [(1, 'beta'), (2, 'shift')]},
             wins_ex={k: float(np.mean(A[:, 3] < A[:, j])) for j, k in [(4, 'beta'), (5, 'shift'), (6, 'static'), (7, 'previous')]},
             diff_in={k: [float(np.mean(A[:, 0] - A[:, j]))] + ci(A[:, 0] - A[:, j]) for j, k in [(1, 'beta'), (2, 'shift')]},
             diff_ex={k: [float(np.mean(A[:, 3] - A[:, j]))] + ci(A[:, 3] - A[:, j]) for j, k in [(4, 'beta'), (5, 'shift'), (6, 'static'), (7, 'previous')]})
    out[str(L)] = o
    P(f'{L:2d} industries, {n} quarters | in sample: ' + ', '.join(f'{k} {v:.4f}' for k, v in o['in_sample'].items()) +
      ' | ex ante: ' + ', '.join(f'{k} {v:.4f}' for k, v in o['ex_ante'].items()))
    P('      contraction minus: ' + '; '.join(f'{k} in {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]' for k, v in o['diff_in'].items()) + ' || ' +
      '; '.join(f'{k} ex {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}] wins {o["wins_ex"][k]:.2f}' for k, v in o['diff_ex'].items()))
results.put('e21_contraction_models', out)
