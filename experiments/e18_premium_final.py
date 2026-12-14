"""E18 (paper 4, final review).
(a) kernel comparison for premium correlations with tau_c estimated only from policy decisions before the midpoint
    (strictly ex ante split sample: first half calibrates the kernel parameter, second half tests);
(b) 95% block-bootstrap intervals for in-sample RMSE differences between kernels;
(c) equality of Delta_pi (correlation estimator) across samples: bootstrap distributions, pairwise p-values;
(d) the law 1/(1 + chi A(T)) fitted to phi(T) and to R^2(T), DI 2018-26."""
import importlib.util
from _common import *
from scipy.optimize import minimize_scalar, least_squares
from relfin import premium
spec = importlib.util.spec_from_file_location('e17', os.path.join(os.path.dirname(__file__), 'e17_premium_robustness.py'))
rng = np.random.default_rng(18)

def bb(n, blk):
    st = rng.integers(0, n, int(np.ceil(n / blk))); return np.concatenate([np.arange(k, k + blk) % n for k in st])[:n]

def kern(T, tc):
    Xz = clock.zeta_dist(T, tc); Xl = bridge.logT_dist(T); Xd = np.abs(T[:, None] - T[None, :])
    return dict(sech_zeta=lambda q: np.cosh(Xz) ** -q, sech_logT=lambda q: np.cosh(Xl) ** -q, exp_dT=lambda q: np.exp(-q * Xd))

def fit(f, C):
    r = minimize_scalar(lambda q: bridge.rmse(f(q), C), bounds=(0, 8), method='bounded'); return r.x, r.fun

sets = []
D, T, Pm, Y, E = premium.di_2003_2017()
for a_, b_ in [(2003, 2010), (2011, 2017)]:
    m = np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); sets.append((f'DI {a_}-{b_}', 'DI', D[m], T, Pm[m], 3, 12))
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; sets.append(('DI 2018-2026', 'DI', D, T[k], Pm[:, k], 4, 26))
for a_, b_, Ts in [(1993, 2008, [.5, 1, 2]), (2016, 2026, [.5, 1, 2, 3])]:
    D, T, Pm, Y, E = premium.ust_premium(dt.date(a_, 1, 1), dt.date(b_, 12, 31), Ts); sets.append((f'UST {a_}-{b_}', 'UST', D, T, Pm, 1, 2))
D, T, Pm, Y, E = premium.uk_premium(); sets.append(('UK 2022-2026', 'UK', D, T, Pm, 1, 4))
D, T, Pm, Y, E = premium.chile_premium()
for a_, b_ in [(2010, 2016), (2017, 2026)]:
    m = np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); sets.append((f'Chile {a_}-{b_}', 'Chile', D[m], T, Pm[m], 1, 6))
out = {}; dists = {}
for lab, mk, D, T, Pm, h, blk in sets:
    full = data.load(mk); dP = Pm[h:] - Pm[:-h]; half = len(dP) // 2; Dm = D[h:][half]
    tc_full = policy.tau_c(full.policy, D[-1], start=max(D[0], full.policy[0][0]))
    tc_ex = policy.tau_c(full.policy, Dm)                                  # 12 years of decisions before the midpoint
    C = np.corrcoef(dP.T); C1 = np.corrcoef(dP[:half].T); C2 = np.corrcoef(dP[half:].T)
    ks = kern(T, tc_ex); split = {nm: bridge.rmse(f(fit(f, C1)[0]), C2) for nm, f in ks.items()}
    kf = kern(T, tc_full); ins = {nm: fit(f, C)[1] for nm, f in kf.items()}
    B = []; Dd = []
    for _ in range(400):
        Cb = np.corrcoef(dP[bb(len(dP), blk)].T)
        if not np.isfinite(Cb).all(): continue
        e = {nm: fit(f, Cb)[1] for nm, f in kf.items()}; B.append((e['sech_zeta'] - e['sech_logT'], e['sech_zeta'] - e['exp_dT']))
        Dd.append(bridge.fit_delta(Cb, clock.zeta_dist(T, tc_full), lo=0, hi=8))
    B = np.array(B); dists[lab] = np.array(Dd)
    ci = lambda j: (float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5)))
    out[lab] = dict(tau_c_full=tc_full, tau_c_ex_ante=tc_ex, split_ex_ante=split, in_sample=ins,
                    diff_vs_logT=float(ins['sech_zeta'] - ins['sech_logT']), diff_vs_logT_ci=ci(0), diff_vs_exp=float(ins['sech_zeta'] - ins['exp_dT']), diff_vs_exp_ci=ci(1))
    o = out[lab]; best_split = min(split, key=split.get); best_in = min(ins, key=ins.get)
    P(f"{lab:16s} tau_c full {tc_full:.2f} ex ante {tc_ex:.2f} | split (ex ante tau): " + ' '.join(f'{k}:{v:.3f}' for k, v in split.items()) + f" -> {best_split} | in-sample best {best_in}")
    P(f"                 in-sample diff vs sech lnT {o['diff_vs_logT']:+.3f} CI {np.round(o['diff_vs_logT_ci'],3)} | vs exp {o['diff_vs_exp']:+.3f} CI {np.round(o['diff_vs_exp_ci'],3)}")
# (c) pairwise equality of Delta_pi (independent samples across markets/regimes)
labs = list(dists); pw = {}
for i in range(len(labs)):
    for j in range(i + 1, len(labs)):
        a, b = dists[labs[i]], dists[labs[j]]; n = min(len(a), len(b)); d = a[:n] - b[:n]
        p = 2 * min(np.mean(d <= 0), np.mean(d >= 0)); pw[f'{labs[i]} | {labs[j]}'] = float(p)
sig = [k for k, v in pw.items() if v < 0.05]
# Holm step-down adjustment for the multiple pairwise tests
ks = sorted(pw, key=pw.get); m = len(ks); holm = {}; run = 0.0
for r, k in enumerate(ks):
    run = max(run, min(1.0, (m - r) * pw[k])); holm[k] = run
sig_h = [k for k in pw if holm[k] < 0.05]
P(f'Holm-adjusted: {len(sig_h)} of {len(pw)} pairs differ at 5%'); [P('   ' + k + f' p_holm={holm[k]:.3f}') for k in sig_h]
P(f'pairwise equality of Delta_pi: {len(sig)} of {len(pw)} pairs differ at 5%'); [P('   ' + k + f' p={pw[k]:.3f}') for k in pw]
# (d) phi vs R2 fit
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; T, Y, E = T[k], Y[:, k], E[:, k]; tc = policy.tau_c(data.load('DI').policy, dt.date(2026, 12, 31), start=dt.date(2018, 1, 1)); fits = {}
for h in [4, 13]:
    dY = Y[h:] - Y[:-h]; dE = E[h:] - E[:-h]; phi = dE.var(0) / dY.var(0); r2 = np.array([np.corrcoef(dY[:, i], dE[:, i])[0, 1] ** 2 for i in range(len(T))])
    res = {}
    for nm, v in [('phi', phi), ('R2', r2)]:
        r = least_squares(lambda p: np.log(1 / (1 + p[0] * clock.A(T, tc))) - np.log(v), [0.3], bounds=([0], [np.inf])); res[nm] = dict(chi=float(r.x[0]), log_rmse=float(np.sqrt(np.mean(r.fun ** 2))))
    fits[f'h{h}w'] = res; P(f'{h}-week: phi fit chi {res["phi"]["chi"]:.2f} log RMSE {res["phi"]["log_rmse"]:.3f} | R2 fit chi {res["R2"]["chi"]:.2f} log RMSE {res["R2"]["log_rmse"]:.3f}')
results.put('e18_premium_final', dict(by_set=out, delta_equality_p=pw, delta_equality_p_holm=holm, phi_vs_r2=fits))
