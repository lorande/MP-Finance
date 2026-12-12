"""E02. Bridge out of sample, year by year (weekly changes).
For each year Y: tau_c from the 12 years before Y (policy only); correlation matrix of year Y.
Models: sech^1/2(zeta) [no free parameter]; sech(zeta/2) [alternative fixed form];
ln T kernel with Delta calibrated on the 5 previous years; free Delta (in-sample, diagnostic).
Also: forward vols from the bridge vs one-factor (rho = 1)."""
from _common import *
out = {}
for n in data.MARKETS:
    c = weekly(n); y0 = data.MARKETS[n]['start']; rows = {}
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y)
        if len(cy.Z) < 30: continue
        w = cy.changes(); C = np.corrcoef(w.T); T = c.T
        tc = tau_before(c, Y); X = clock.zeta_dist(T, tc)
        prev = c.between(dt.date(Y - 5, 1, 1), dt.date(Y - 1, 12, 31))
        if len(prev.Z) < 100: continue
        Cp = np.corrcoef(prev.changes().T); Xl = bridge.logT_dist(T)
        dl = bridge.fit_delta(Cp, Xl, hi=5)
        s = w.std(0); Ce = np.cov(w.T)
        so = np.sqrt(np.diag(hjm.jacobian(T) @ Ce @ hjm.jacobian(T).T))
        rows[Y] = dict(tau_c=tc, sech_half=bridge.rmse(np.cosh(X) ** -0.5, C), sech_x2=bridge.rmse(np.cosh(X / 2) ** -1, C),
                       lnT_calibrated=bridge.rmse(np.cosh(Xl) ** -dl, C), delta_free=bridge.fit_delta(C, X, hi=5),
                       hjm_bridge=float(np.mean(abs(hjm.bridge_forward_vols(s, np.cosh(X) ** -0.5, T) / so - 1))),
                       hjm_one_factor=float(np.mean(abs(hjm.one_factor_forward_vols(s, T) / so - 1))))
    k = lambda f: float(np.median([r[f] for r in rows.values()]))
    summ = dict(years=len(rows), first=min(rows), last=max(rows), median_rmse_sech_half=k('sech_half'), median_rmse_sech_x2=k('sech_x2'),
                median_rmse_lnT=k('lnT_calibrated'), median_delta_free=k('delta_free'),
                share_years_sech_half_beats_lnT=float(np.mean([r['sech_half'] < r['lnT_calibrated'] for r in rows.values()])),
                median_hjm_bridge=k('hjm_bridge'), median_hjm_one_factor=k('hjm_one_factor'),
                share_years_bridge_beats_one_factor=float(np.mean([r['hjm_bridge'] < r['hjm_one_factor'] for r in rows.values()])))
    out[n] = dict(summary=summ, by_year=rows)
    P(f"{n:9s} {summ['first']}-{summ['last']} ({summ['years']} y): RMSE sech^1/2 {summ['median_rmse_sech_half']:.3f} | sech(x/2) {summ['median_rmse_sech_x2']:.3f} | lnT calib {summ['median_rmse_lnT']:.3f} | free Delta {summ['median_delta_free']:.2f} | HJM err bridge {summ['median_hjm_bridge']*100:.1f}% vs 1F {summ['median_hjm_one_factor']*100:.1f}% (bridge wins {summ['share_years_bridge_beats_one_factor']*100:.0f}% of years)")
results.put('e02_bridge_oos', out)
