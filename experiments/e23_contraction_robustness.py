"""E23 (paper 3, review). Robustness of the contraction law.
(a) kappa with era fixed effects (1926-45, 1946-72, 1973-99, 2000-26) and with decade fixed effects: the slope of
    ln(1 - rho_ij) on ln sigma_m within eras, pair fixed effects.
(b) windows of half-years and years instead of quarters.
(c) selection at 49 industries: the 36 industries complete since 1926 against all industries complete since July 1969,
    over 1969-2026.
(d) exponent implied by constant betas and constant idiosyncratic variances (full-sample estimates): with
    a_i^2 = b_i^2 s_m^2 / (b_i^2 s_m^2 + v_i) and rho_ij = a_i a_j, the slope of ln(1 - rho_ij) on ln sigma_m.
(e) hierarchy: minimum spanning trees and average-linkage dendrograms of the mean distance matrices
    d = sqrt(2(1 - rho)) in the high- and low-volatility terciles (share of common MST edges, cophenetic correlation),
    against random halves of the middle tercile."""
from _common import *
from relfin import equity
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import squareform
rng = np.random.default_rng(23)
pan = equity.Panel(); D = pan.dates
ERAS = [(1926, 1945), (1946, 1972), (1973, 1999), (2000, 2026)]

def windows(kind):
    if kind == 'quarter': k = np.array([d.year * 4 + (d.month - 1) // 3 for d in D]); mn = 50
    elif kind == 'half': k = np.array([d.year * 2 + (d.month - 1) // 6 for d in D]); mn = 100
    else: k = np.array([d.year for d in D]); mn = 200
    return [np.where(k == u)[0] for u in np.unique(k) if (k == u).sum() >= mn]

def panel(V, W):
    iu = np.triu_indices(V.shape[1], 1)
    Y = np.array([np.log(np.clip(1 - np.corrcoef(V[w].T)[iu], 1e-4, None)) for w in W]); lv = np.array([np.log(pan.mkt[w].std() * np.sqrt(252)) for w in W])
    yr = np.array([D[w[0]].year for w in W]); return Y, lv, yr

def kappa_fe(Y, lv, groups=None):
    q = Y.mean(1) - Y.mean(); x = lv.copy()
    if groups is not None:
        for g in np.unique(groups):
            m = groups == g; q[m] -= q[m].mean(); x[m] -= x[m].mean()
    else:
        x = x - x.mean()
    return -float(x @ q / (x @ x))

def boot(f, n, blk, B=500):
    out = []
    for _ in range(B):
        st = rng.integers(0, n, int(np.ceil(n / blk))); i = np.concatenate([np.arange(s, s + blk) % n for s in st])[:n]; out.append(f(i))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

out = dict(fe={}, windows={}, selection49={}, const_beta={}, hierarchy={})
Wq = windows('quarter')
for L in equity.LEVELS:
    V = pan.ind[L]; full = np.isfinite(V).all(0); Vf = V[:, full]
    Y, lv, yr = panel(Vf, Wq); era = np.digitize(yr, [1946, 1973, 2000]); dec = yr // 10
    k0 = kappa_fe(Y, lv); ke = kappa_fe(Y, lv, era); kd = kappa_fe(Y, lv, dec)
    o = dict(kappa=k0, kappa_era_fe=ke, kappa_era_fe_ci=boot(lambda i: kappa_fe(Y[i], lv[i], era[i]), len(lv), 8),
             kappa_decade_fe=kd, kappa_decade_fe_ci=boot(lambda i: kappa_fe(Y[i], lv[i], dec[i]), len(lv), 8))
    out['fe'][str(L)] = o
    P(f'{L:2d} industries: kappa {k0:.3f} | era FE {ke:.3f} [{o["kappa_era_fe_ci"][0]:.3f},{o["kappa_era_fe_ci"][1]:.3f}] | decade FE {kd:.3f} [{o["kappa_decade_fe_ci"][0]:.3f},{o["kappa_decade_fe_ci"][1]:.3f}]')
    wo = {}
    for kind, blk in [('half', 4), ('year', 2)]:
        Yw, lw, _ = panel(Vf, windows(kind)); wo[kind] = dict(kappa=kappa_fe(Yw, lw), ci=boot(lambda i: kappa_fe(Yw[i], lw[i]), len(lw), blk), n=len(lw))
    out['windows'][str(L)] = wo
    P('      windows: ' + ' | '.join(f'{k} {v["kappa"]:.3f} [{v["ci"][0]:.3f},{v["ci"][1]:.3f}] (n={v["n"]})' for k, v in wo.items()))
    # (d) constant betas
    m = pan.mkt; b = np.array([np.cov(Vf[:, i], m)[0, 1] / m.var() for i in range(Vf.shape[1])]); v = np.array([np.var(Vf[:, i] - b[i] * m) for i in range(Vf.shape[1])])
    iu = np.triu_indices(Vf.shape[1], 1); Yb = []
    for w in Wq:
        sm2 = pan.mkt[w].var(); a = np.sqrt(b ** 2 * sm2 / (b ** 2 * sm2 + v)); Yb.append(np.log(1 - np.outer(a, a)[iu]))
    out['const_beta'][str(L)] = dict(kappa_implied=kappa_fe(np.array(Yb), lv))
    P(f'      constant betas imply kappa {out["const_beta"][str(L)]["kappa_implied"]:.3f}')
    # (e) hierarchy
    t = np.quantile(lv, [1 / 3, 2 / 3]); lo, mid, hi = lv <= t[0], (lv > t[0]) & (lv <= t[1]), lv > t[1]
    D1 = 1 - np.exp(Y)
    def tree(mask):
        d = np.sqrt(2 * np.clip(D1[mask].mean(0), 1e-9, None)); M = squareform(d)
        T = minimum_spanning_tree(M).tocoo(); E = set(tuple(sorted(e)) for e in zip(T.row, T.col))
        Z = linkage(d, 'average'); return E, cophenet(Z)
    def comp(a, b):
        Ea, ca = tree(a); Eb, cb = tree(b); return len(Ea & Eb) / len(Ea), float(np.corrcoef(ca, cb)[0, 1])
    mst_hl, coph_hl = comp(hi, lo); im = np.where(mid)[0]; bench = []
    for _ in range(200):
        p_ = rng.permutation(im); ma = np.zeros(len(lv), bool); ma[p_[:len(p_) // 2]] = True; mb = np.zeros(len(lv), bool); mb[p_[len(p_) // 2:]] = True
        bench.append(comp(ma, mb))
    bench = np.array(bench)
    out['hierarchy'][str(L)] = dict(mst_common_high_low=mst_hl, coph_corr_high_low=coph_hl, bench_mst_median=float(np.median(bench[:, 0])), bench_mst_p05=float(np.percentile(bench[:, 0], 5)),
                                    bench_coph_median=float(np.median(bench[:, 1])), bench_coph_p05=float(np.percentile(bench[:, 1], 5)))
    h = out['hierarchy'][str(L)]
    P(f'      hierarchy high vs low: MST common edges {mst_hl:.2f} (halves {h["bench_mst_median"]:.2f}, p05 {h["bench_mst_p05"]:.2f}); cophenetic corr {coph_hl:.3f} (halves {h["bench_coph_median"]:.3f}, p05 {h["bench_coph_p05"]:.3f})')
# (c) selection at 49
V = pan.ind[49]; t0 = np.searchsorted(D, dt.date(1969, 7, 1)); W69 = [w for w in Wq if w[0] >= t0]
for nm, cols in [('36 complete since 1926', np.isfinite(V).all(0)), ('all complete since 1969', np.isfinite(V[t0:]).all(0))]:
    Y, lv, _ = panel(V[:, cols], W69); out['selection49'][nm] = dict(n_ind=int(cols.sum()), kappa=kappa_fe(Y, lv), ci=boot(lambda i: kappa_fe(Y[i], lv[i]), len(lv), 8), n_quarters=len(lv))
    P(f'49 industries, 1969-2026, {nm} ({cols.sum()}): kappa {out["selection49"][nm]["kappa"]:.3f} [{out["selection49"][nm]["ci"][0]:.3f},{out["selection49"][nm]["ci"][1]:.3f}]')
results.put('e23_contraction_robustness', out)
