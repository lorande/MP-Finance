"""E09. Bridge sech^1/2 (no free parameter; tau_c from policy) vs string kernel with log psychological time
(Le Coz-Bouchaud BBD2 form; psi and mu calibrated on the 5 previous years), year by year out of sample."""
from _common import *
from scipy.optimize import minimize
from relfin import stringmodel
out = {}
for n in data.CORE + ['UK']:
    c = weekly(n); y0 = data.MARKETS[n]['start']; T = c.T; rows = {}
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y)
        if len(cy.Z) < 30: continue
        C = np.corrcoef(cy.changes().T)
        prev = c.between(dt.date(Y - 5, 1, 1), dt.date(Y - 1, 12, 31))
        if len(prev.Z) < 100: continue
        Cp = np.corrcoef(prev.changes().T)
        obj = lambda p: bridge.rmse(stringmodel.kernel(T, np.exp(p[0]), np.exp(p[1])), Cp)
        best = min((minimize(obj, x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-5, maxiter=300)) for x0 in ([np.log(2), 0.0], [np.log(6), np.log(3)], [np.log(1), np.log(0.5)])), key=lambda r: r.fun)
        Ks = stringmodel.kernel(T, np.exp(best.x[0]), np.exp(best.x[1]))
        tc = tau_before(c, Y)
        rows[Y] = dict(bridge=bridge.rmse(bridge.kernel(T, tc), C), string=bridge.rmse(Ks, C), string_in_sample=float(best.fun), psi_months=float(np.exp(best.x[0])), mu=float(np.exp(best.x[1])))
    med = lambda f: float(np.median([r[f] for r in rows.values()]))
    out[n] = dict(median_bridge=med('bridge'), median_string=med('string'), median_psi_months=med('psi_months'),
                  share_years_bridge_better=float(np.mean([r['bridge'] < r['string'] for r in rows.values()])), by_year=rows)
    o = out[n]; P(f"{n:7s} OOS RMSE bridge {o['median_bridge']:.3f} (0 free par.) | string {o['median_string']:.3f} (2 par., psi ~ {o['median_psi_months']:.1f} m) | bridge better in {o['share_years_bridge_better']*100:.0f}% of years")
results.put('e09_string_comparison', out)
