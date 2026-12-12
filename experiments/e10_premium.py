"""E10. Term premium from surveys, by market and regime:
- level: theta = mean premium / (sigma_T sqrt(T)) (premium per unit of total volatility to maturity; independent of tau_c).
  theta_A = mean premium / (sigma_T sqrt(A(T))) is kept as a secondary measure (it depends on tau_c);
- shape of premium shocks: Delta_pi from regression on the long vertex T_L, normalized by the premium's own vol,
  and Delta from the correlations of premium changes;
- realized vs ex ante (DI, Chile): zero rate minus realized average policy rate vs zero rate minus survey path."""
from _common import *
from scipy.optimize import minimize_scalar
from relfin import premium

def sig_curve(name, tenors, a, b):
    c = data.load(name).weekly().between(a, b); k = [int(np.argmin(abs(c.T - t))) for t in tenors]
    return stats.sigma(c.Z[:, k], 52)

def shape(P, T, tc, k, h=1):
    dP = P[h:] - P[:-h]; sP = dP.std(0)
    b = np.array([np.cov(dP[:, j], dP[:, k])[0, 1] / np.var(dP[:, k]) for j in range(len(T))])
    g = (b / sP) / (b[k] / sP[k]); z = clock.zeta(T, tc); x = np.abs(z - z[k]); mm = (np.arange(len(T)) != k) & (g > 0)
    Dreg = minimize_scalar(lambda q: np.sum((np.log(g[mm]) + q * np.log(np.cosh(x[mm]))) ** 2), bounds=(0, 8), method='bounded').x
    Dcor = bridge.fit_delta(np.corrcoef(dP.T), clock.zeta_dist(T, tc), lo=0, hi=8)
    return float(Dreg), float(Dcor), len(dP)

def realized(changes, dates, T, sub=-0.0, step=7):
    out = []
    for d in dates:
        end = d + dt.timedelta(days=int(T * 365.25))
        if end > changes[-1][0] + dt.timedelta(days=400) or end > dt.date(2026, 12, 1): out.append(np.nan); continue
        out.append(np.mean([policy.rate_at(changes, d + dt.timedelta(days=q)) for q in range(0, int(T * 365.25), step)]) * 100 + sub)
    return np.array(out)

out = {}
sets = []
D, T, Pm, Y, E = premium.di_2003_2017()
for a_, b_ in [(2003, 2010), (2011, 2017)]:
    m = np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); sets.append((f'DI {a_}-{b_}', 'DI', D[m], T, Pm[m], Y[m], 3))
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; sets.append(('DI 2018-2026', 'DI', D, T[k], Pm[:, k], Y[:, k], 4))
for a_, b_, Ts in [(1993, 2008, [.5, 1, 2]), (2016, 2026, [.5, 1, 2, 3])]:
    D, T, Pm, Y, E = premium.ust_premium(dt.date(a_, 1, 1), dt.date(b_, 12, 31), Ts); sets.append((f'UST {a_}-{b_}', 'UST', D, T, Pm, Y, 1))
D, T, Pm, Y, E = premium.uk_premium(); sets.append(('UK 2022-2026', 'UK', D, T, Pm, Y, 1))
D, T, Pm, Y, E = premium.canada_premium(); sets.append(('Canada 2023-2026', 'Canada', D, T, Pm, Y, 1))
D, T, Pm, Y, E = premium.chile_premium()
for a_, b_ in [(2010, 2016), (2017, 2026)]:
    m = np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D]); sets.append((f'Chile {a_}-{b_}', 'Chile', D[m], T, Pm[m], Y[m], 1))
for lab, mk, D, T, Pm, Y, h in sets:
    full = data.load(mk); a, b = D[0], D[-1]
    tc = policy.tau_c(full.policy, b, start=max(a, full.policy[0][0]))
    sig = sig_curve(mk, T, a, b); sA = sig * np.sqrt(clock.A(T, tc))
    th = Pm.mean(0) / (sig * np.sqrt(T)); thA = Pm.mean(0) / sA
    kL = int(np.argmin(abs(T - 2.0))) if T.max() >= 2 else len(T) - 1
    Dreg, Dcor, n = shape(Pm, T, tc, kL, h)
    o = dict(n=len(D), first=a, last=b, tenors=T, tau_c=tc, mean_premium_bp=Pm.mean(0), theta_by_tenor=th, theta=float(np.mean(th)), theta_A_by_tenor=thA, theta_A=float(np.mean(thA)),
             delta_pi_regression=Dreg, delta_pi_correlation=Dcor, n_changes=n, T_L=float(T[kL]))
    out[lab] = o
    P(f"{lab:17s} n={len(D):3d} tau_c {tc:.2f} | premium {np.round(Pm.mean(0),0)} bp | theta {o['theta']:.2f} {np.round(th,2)} (theta_A {o['theta_A']:.2f}) | Delta_pi reg {Dreg:.2f} corr {Dcor:.2f} (n chg {n})")
# realized vs ex ante (DI 2003-17 at 1y and 2y; Chile 1y, 2y)
rv = {}
D, T, Pm, Y, E = premium.di_2003_2017(); sel = data.load('DI').policy
for t in [1.0, 2.0]:
    k = int(np.argmin(abs(T - t))); R = realized(sel, D, t, sub=-10.0); m = np.isfinite(R)
    for a_, b_ in [(2003, 2010), (2011, 2017)]:
        mm = m & np.array([dt.date(a_, 1, 1) <= d <= dt.date(b_, 12, 31) for d in D])
        rv[f'DI {a_}-{b_} {t:.0f}y'] = dict(ex_ante=float(Pm[mm, k].mean()), realized=float((Y[mm, k] - R[mm]).mean()), n=int(mm.sum()))
D, T, Pm, Y, E = premium.chile_premium(); tpm = data.load('Chile').policy
for t in [1.0, 2.0]:
    k = int(np.argmin(abs(T - t))); R = realized(tpm, D, t); m = np.isfinite(R)
    rv[f'Chile 2010-2026 {t:.0f}y'] = dict(ex_ante=float(Pm[m, k].mean()), realized=float((Y[m, k] - R[m]).mean()), n=int(m.sum()))
for kk, v in rv.items(): P(f'  realized vs ex ante {kk}: ex ante {v["ex_ante"]:+.0f} bp | realized {v["realized"]:+.0f} bp (n={v["n"]})')
results.put('e10_premium', dict(by_set=out, realized_vs_ex_ante=rv))
