"""E16 (paper 4). Uncertainty for the survey-based premium results of E10/E11, by moving-block bootstrap over survey dates
(block = about six months of surveys): premium level theta = pi/(sigma sqrt(T)); Delta_pi by regression on T_L and by
correlations; their difference; realized minus ex ante premium (DI, Chile); chi in phi(T) = 1/(1 + chi A(T)) (DI 2018-26)."""
import importlib.util
from _common import *
from scipy.optimize import least_squares
from relfin import premium
spec = importlib.util.spec_from_file_location('e10', os.path.join(os.path.dirname(__file__), 'e10_premium.py'))
rng = np.random.default_rng(16)

def shape(dP, T, tc, k):
    from scipy.optimize import minimize_scalar
    sP = dP.std(0)
    b = np.array([np.cov(dP[:, j], dP[:, k])[0, 1] / np.var(dP[:, k]) for j in range(len(T))])
    g = (b / sP) / (b[k] / sP[k]); z = clock.zeta(T, tc); x = np.abs(z - z[k]); mm = (np.arange(len(T)) != k) & (g > 0)
    Dreg = minimize_scalar(lambda q: np.sum((np.log(g[mm]) + q * np.log(np.cosh(x[mm]))) ** 2), bounds=(0, 8), method='bounded').x
    Dcor = bridge.fit_delta(np.corrcoef(dP.T), clock.zeta_dist(T, tc), lo=0, hi=8)
    return float(Dreg), float(Dcor)

def sig_curve(name, tenors, a, b):
    c = data.load(name).weekly().between(a, b); k = [int(np.argmin(abs(c.T - t))) for t in tenors]
    return stats.sigma(c.Z[:, k], 52)

def bb(n, blk):
    st = rng.integers(0, n, int(np.ceil(n / blk))); return np.concatenate([np.arange(k, k + blk) % n for k in st])[:n]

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
out = {}
for lab, mk, D, T, Pm, h, blk in sets:
    full = data.load(mk); tc = policy.tau_c(full.policy, D[-1], start=max(D[0], full.policy[0][0]))
    sig = sig_curve(mk, T, D[0], D[-1]); kL = int(np.argmin(abs(T - 2.0))) if T.max() >= 2 else len(T) - 1
    dP = Pm[h:] - Pm[:-h]
    th0 = float(np.mean(Pm.mean(0) / (sig * np.sqrt(T)))); dr0, dc0 = shape(dP, T, tc, kL)
    B = []
    for _ in range(500):
        Pb = Pm[bb(len(Pm), blk)]; dPb = dP[bb(len(dP), blk)]          # levels and changes resampled in blocks
        try:
            dr, dc = shape(dPb, T, tc, kL)
        except Exception:
            continue
        B.append((np.mean(Pb.mean(0) / (sig * np.sqrt(T))), dr, dc, dr - dc))
    B = np.array(B); ci = lambda j: (float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5)))
    out[lab] = dict(n=len(D), theta=th0, theta_ci=ci(0), delta_reg=dr0, delta_reg_ci=ci(1), delta_corr=dc0, delta_corr_ci=ci(2), diff_ci=ci(3))
    o = out[lab]; P(f"{lab:16s} n={o['n']:3d} theta {th0:.2f} {np.round(o['theta_ci'],2)} | Delta_pi reg {dr0:.2f} {np.round(o['delta_reg_ci'],2)} corr {dc0:.2f} {np.round(o['delta_corr_ci'],2)} | reg-corr CI {np.round(o['diff_ci'],2)}")
# realized minus ex ante with block bootstrap (overlapping horizons: block = horizon)
rv = {}
def realized(changes, dates, Tq, sub=0.0):
    r = []
    for d in dates:
        end = d + dt.timedelta(days=int(Tq * 365.25))
        if end > dt.date(2026, 12, 1): r.append(np.nan); continue
        r.append(np.mean([policy.rate_at(changes, d + dt.timedelta(days=q)) for q in range(0, int(Tq * 365.25), 7)]) * 100 + sub)
    return np.array(r)
D, T, Pm, Y, E = premium.di_2003_2017(); sel = data.load('DI').policy
for Tq in [1.0, 2.0]:
    k = int(np.argmin(abs(T - Tq))); R = realized(sel, D, Tq, sub=-10.0)
    for a_, b_ in [(2003, 2010), (2011, 2017)]:
        m = np.isfinite(R) & np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); x = (Y[m, k] - R[m]) - Pm[m, k]
        blk = int(Tq * 26); Bm = [x[bb(len(x), blk)].mean() for _ in range(4000)]
        rv[f'DI {a_}-{b_} {Tq:.0f}y'] = dict(ex_ante=float(Pm[m, k].mean()), realized=float((Y[m, k] - R[m]).mean()), diff=float(x.mean()), ci95=(float(np.percentile(Bm, 2.5)), float(np.percentile(Bm, 97.5))), n=int(m.sum()))
D, T, Pm, Y, E = premium.chile_premium(); tpm = data.load('Chile').policy
for Tq in [1.0, 2.0]:
    k = int(np.argmin(abs(T - Tq))); R = realized(tpm, D, Tq); m = np.isfinite(R); x = (Y[m, k] - R[m]) - Pm[m, k]
    blk = int(Tq * 12); Bm = [x[bb(len(x), blk)].mean() for _ in range(4000)]
    rv[f'Chile 2010-2026 {Tq:.0f}y'] = dict(ex_ante=float(Pm[m, k].mean()), realized=float((Y[m, k] - R[m]).mean()), diff=float(x.mean()), ci95=(float(np.percentile(Bm, 2.5)), float(np.percentile(Bm, 97.5))), n=int(m.sum()))
for kk, v in rv.items(): P(f"  realized - ex ante {kk}: {v['diff']:+.0f} bp {np.round(v['ci95'],0)} (ex ante {v['ex_ante']:+.0f}, realized {v['realized']:+.0f}, n={v['n']})")
# chi CI (DI 2018-26, 13-week changes)
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; T, Y, E = T[k], Y[:, k], E[:, k]; tc = policy.tau_c(data.load('DI').policy, dt.date(2026, 12, 31), start=dt.date(2018, 1, 1))
chis = {}
for h in [4, 13]:
    dE_all = E[h:] - E[:-h]; dY_all = Y[h:] - Y[:-h]
    def chi(ii):
        dE, dY = dE_all[ii], dY_all[ii]; phi = dE.var(0) / dY.var(0)
        return least_squares(lambda p: np.log(1 / (1 + p[0] * clock.A(T, tc))) - np.log(phi), [0.3], bounds=([0], [np.inf])).x[0]
    base = chi(np.arange(len(dE_all))); Bc = [chi(bb(len(dE_all), 52)) for _ in range(500)]
    chis[f'h{h}w'] = dict(chi=float(base), ci95=(float(np.percentile(Bc, 2.5)), float(np.percentile(Bc, 97.5))))
    P(f"  chi ({h}-week changes) {base:.2f} {np.round(chis[f'h{h}w']['ci95'],2)}")
results.put('e16_premium_stats', dict(by_set=out, realized_vs_ex_ante=rv, chi=chis, tau_c_DI_2018_2026=tc))
