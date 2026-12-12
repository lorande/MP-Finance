"""E12. Which clock? zeta = 1/2 ln A(T) (variance of the policy displacement, the trajectory) vs
zeta = 1/2 ln A_avg(T) (variance of the average policy rate up to T). Same tau_c, same out-of-sample design as E02."""
from _common import *
out = {}
for n in data.MARKETS:
    c = weekly(n); y0 = data.MARKETS[n]['start']; rows = {}
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y)
        if len(cy.Z) < 30: continue
        C = np.corrcoef(cy.changes().T); T = c.T; tc = tau_before(c, Y)
        zA = 0.5 * np.log(clock.A(T, tc)); zB = 0.5 * np.log(clock.A_avg(T, tc))
        XA = np.abs(zA[:, None] - zA[None, :]); XB = np.abs(zB[:, None] - zB[None, :])
        rows[Y] = dict(rmse_A=bridge.rmse(np.cosh(XA) ** -0.5, C), rmse_avg=bridge.rmse(np.cosh(XB) ** -0.5, C),
                       delta_A=bridge.fit_delta(C, XA, hi=5), delta_avg=bridge.fit_delta(C, XB, hi=5))
    k = lambda f: float(np.median([r[f] for r in rows.values()]))
    out[n] = dict(median_rmse_A=k('rmse_A'), median_rmse_avg=k('rmse_avg'), median_delta_A=k('delta_A'), median_delta_avg=k('delta_avg'),
                  share_years_A_better=float(np.mean([r['rmse_A'] < r['rmse_avg'] for r in rows.values()])), years=len(rows), by_year=rows)
    o = out[n]; P(f"{n:9s} RMSE sech^1/2: trajectory clock A {o['median_rmse_A']:.3f} | average clock {o['median_rmse_avg']:.3f} | A better in {o['share_years_A_better']*100:.0f}% of {o['years']} years | free Delta {o['median_delta_A']:.2f} vs {o['median_delta_avg']:.2f}")
results.put('e12_clock_average', out)
