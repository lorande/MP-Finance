"""E17 (paper 4 review). Robustness of premium propagation and of the policy share.
(a) Delta_pi from the correlation matrix excluding all pairs that involve the reference vertex T_L;
(b) competing one-parameter kernels for premium correlations: sech^D(zeta), sech^D(1/2 ln T ratio), exp(-b|T_i - T_j|);
    in-sample RMSE and split-sample (first half calibrates, second half tests);
(c) harmonized design: changes over about one quarter and common maturities {0.5, 1, 2} ({1, 2, 3} for the UK);
(d) exact variance decomposition var(dY) = var(dE) + var(dP) + 2 cov(dE, dP), DI 2018-26;
(e) sensitivity of the regression estimate to the reference vertex T_L."""
from _common import *
from scipy.optimize import minimize_scalar
from relfin import premium

def fitD(C, X, mask=None):
    return bridge.fit_delta(C, X, lo=0, hi=8, mask=mask)

def reg_delta(dP, T, tc, k):
    sP = dP.std(0); b = np.array([np.cov(dP[:, j], dP[:, k])[0, 1] / np.var(dP[:, k]) for j in range(len(T))])
    g = (b / sP) / (b[k] / sP[k]); z = clock.zeta(T, tc); x = np.abs(z - z[k]); mm = (np.arange(len(T)) != k) & (g > 0)
    if mm.sum() == 0: return np.nan
    return float(minimize_scalar(lambda q: np.sum((np.log(g[mm]) + q * np.log(np.cosh(x[mm]))) ** 2), bounds=(0, 8), method='bounded').x)

def kernels(C, T, tc):
    Xz = clock.zeta_dist(T, tc); Xl = bridge.logT_dist(T); Xd = np.abs(T[:, None] - T[None, :])
    fz = lambda q, C: np.cosh(Xz) ** -q; fl = lambda q, C: np.cosh(Xl) ** -q; fe = lambda q, C: np.exp(-q * Xd)
    return dict(sech_zeta=fz, sech_logT=fl, exp_dT=fe)

def fit_k(f, C):
    r = minimize_scalar(lambda q: bridge.rmse(f(q, C), C), bounds=(0, 8), method='bounded'); return r.x, r.fun

sets = []
D, T, Pm, Y, E = premium.di_2003_2017()
for a_, b_ in [(2003, 2010), (2011, 2017)]:
    m = np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); sets.append((f'DI {a_}-{b_}', 'DI', D[m], T, Pm[m], 3, 6))
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; sets.append(('DI 2018-2026', 'DI', D, T[k], Pm[:, k], 4, 13))
for a_, b_, Ts in [(1993, 2008, [.5, 1, 2]), (2016, 2026, [.5, 1, 2, 3])]:
    D, T, Pm, Y, E = premium.ust_premium(dt.date(a_, 1, 1), dt.date(b_, 12, 31), Ts); sets.append((f'UST {a_}-{b_}', 'UST', D, T, Pm, 1, 1))
D, T, Pm, Y, E = premium.uk_premium(); sets.append(('UK 2022-2026', 'UK', D, T, Pm, 1, 2))
D, T, Pm, Y, E = premium.chile_premium()
for a_, b_ in [(2010, 2016), (2017, 2026)]:
    m = np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); sets.append((f'Chile {a_}-{b_}', 'Chile', D[m], T, Pm[m], 1, 3))
out = {}
for lab, mk, D, T, Pm, h, hq in sets:
    full = data.load(mk); tc = policy.tau_c(full.policy, D[-1], start=max(D[0], full.policy[0][0]))
    dP = Pm[h:] - Pm[:-h]; C = np.corrcoef(dP.T); kL = int(np.argmin(abs(T - 2.0))) if T.max() >= 2 else len(T) - 1
    X = clock.zeta_dist(T, tc); iu = np.triu_indices(len(T), 1); excl = np.array([i != kL and j != kL for i, j in zip(*iu)])
    o = dict(tau_c=tc, delta_corr_all=fitD(C, X), delta_corr_excl=fitD(C, X, excl) if excl.sum() >= 1 else None, n_pairs_excl=int(excl.sum()),
             delta_reg_by_TL={float(T[j]): reg_delta(dP, T, tc, j) for j in range(len(T)) if T[j] >= 1})
    # (b) kernels: in-sample and split sample
    half = len(dP) // 2; C1 = np.corrcoef(dP[:half].T); C2 = np.corrcoef(dP[half:].T); ks = kernels(C, T, tc); kb = {}
    for nm, f in ks.items():
        q, e_in = fit_k(f, C); q1, _ = fit_k(f, C1); kb[nm] = dict(param=float(q), rmse_in=float(e_in), rmse_split=bridge.rmse(f(q1, C2), C2))
    o['kernels'] = kb
    # (c) harmonized: quarter-like changes, common maturities
    common = [1, 2, 3] if mk == 'UK' else [.5, 1, 2]; sel = [int(np.argmin(abs(T - c_))) for c_ in common if np.min(abs(T - c_)) < 1e-6]
    if len(sel) == 3:
        dq = Pm[hq:, sel] - Pm[:-hq, sel]; Tc = T[sel]; kq = 2
        o['harmonized'] = dict(tenors=Tc, h=hq, n=len(dq), delta_corr=fitD(np.corrcoef(dq.T), clock.zeta_dist(Tc, tc)), delta_reg=reg_delta(dq, Tc, tc, kq))
    out[lab] = o
    hz = o.get('harmonized', {}); f2 = lambda v: 'n/a' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.2f}'
    P(f"{lab:16s} corr all {o['delta_corr_all']:.2f} | corr excl. T_L {f2(o['delta_corr_excl'])} ({o['n_pairs_excl']} pairs) | reg by T_L " + ' '.join(f'{t:g}:{f2(v)}' for t, v in o['delta_reg_by_TL'].items()) +
      f" | harmonized corr {f2(hz.get('delta_corr'))} reg {f2(hz.get('delta_reg'))}")
    P('                 kernels (RMSE in / split): ' + ' | '.join(f"{k}: {v['rmse_in']:.3f}/{v['rmse_split']:.3f}" for k, v in kb.items()))
# (d) exact variance decomposition, DI 2018-26
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; T, Y, E, Pm = T[k], Y[:, k], E[:, k], Pm[:, k]; dec = {}
for h in [4, 13]:
    dY = Y[h:] - Y[:-h]; dE = E[h:] - E[:-h]; dR = dY - dE; vY = dY.var(0)
    dec[f'h{h}w'] = dict(T=T, share_policy=dE.var(0) / vY, share_premium=dR.var(0) / vY, share_cov=2 * np.array([np.cov(dE[:, i], dR[:, i])[0, 1] for i in range(len(T))]) / vY,
                        r2=np.array([np.corrcoef(dY[:, i], dE[:, i])[0, 1] ** 2 for i in range(len(T))]))
    d = dec[f'h{h}w']; P(f'DI 2018-26 {h}-week: policy {np.round(d["share_policy"],2)} + premium {np.round(d["share_premium"],2)} + 2cov {np.round(d["share_cov"],2)} | R2 {np.round(d["r2"],2)}')
results.put('e17_premium_robustness', dict(by_set=out, variance_decomposition=dec))
