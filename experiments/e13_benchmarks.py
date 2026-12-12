"""E13. Robustness of the bridge kernel (paper 1 review):
(1) historical correlation matrices of the previous 5 years and previous year as forecasts;
(2) universal tau_c: (a) median across markets over 2015-2026 (retrospective; sensitivity analysis) and
    (b) ex ante: for year Y, median across markets of the tau_c estimated on the 12 years before Y;
(3) confidence intervals for the median yearly free exponent (bootstrap over years);
(4) significance of yearly RMSE differences: circular moving-block bootstrap over years (blocks of 3 years, to allow for the
    serial dependence created by overlapping calibration windows), iid bootstrap and Wilcoxon for reference, lag-1 autocorrelation;
(5) common maturity grid {0.25, 0.5, 1, 2, 3, 5, 10}."""
from _common import *
from scipy.stats import wilcoxon
rng = np.random.default_rng(13)
GRID = [.25, .5, 1, 2, 3, 5, 10]
tau_univ = float(np.median([policy.tau_c(data.load(n).policy, dt.date(2026, 12, 31), start=dt.date(2015, 1, 1)) for n in data.MARKETS]))
_pols = {n: data.load(n).policy for n in data.MARKETS}
tau_ex_ante = {Y: float(np.median([policy.tau_c(_pols[n], dt.date(Y - 1, 12, 31)) for n in data.MARKETS])) for Y in range(2003, 2027)}

def boot_ci(x, f=np.median, B=4000):
    x = np.asarray(x); s = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def block_ci(x, blk=3, B=4000):
    x = np.asarray(x); n = len(x); s = []
    for _ in range(B):
        st = rng.integers(0, n, int(np.ceil(n / blk))); idx = np.concatenate([(np.arange(k, k + blk)) % n for k in st])[:n]
        s.append(x[idx].mean())
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def compare(a, b):
    d = np.asarray(a) - np.asarray(b)          # negative: kernel better
    lo, hi = block_ci(d); lo_iid, hi_iid = boot_ci(d, np.mean)
    p = float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else None
    ac1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if len(d) > 3 else None
    return dict(mean_diff=float(d.mean()), ci95=(lo, hi), ci95_iid=(lo_iid, hi_iid), wilcoxon_p=p, lag1_autocorr=ac1, share_kernel_better=float(np.mean(d < 0)))

out = dict(tau_universal=tau_univ, tau_universal_ex_ante=tau_ex_ante)
for n in data.CORE:
    c = weekly(n); y0 = data.MARKETS[n]['start']; rows = []
    sel = [int(np.argmin(abs(c.T - g))) for g in GRID if np.min(abs(c.T - g)) < 1e-9]
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y)
        if len(cy.Z) < 30: continue
        prev5 = c.between(dt.date(Y - 5, 1, 1), dt.date(Y - 1, 12, 31)); prev1 = c.year(Y - 1)
        if len(prev5.Z) < 100 or len(prev1.Z) < 30: continue
        C = np.corrcoef(cy.changes().T); tc = tau_before(c, Y); X = clock.zeta_dist(c.T, tc)
        K = np.cosh(X) ** -0.5; Ku = np.cosh(clock.zeta_dist(c.T, tau_univ)) ** -0.5; Kx = np.cosh(clock.zeta_dist(c.T, tau_ex_ante[Y])) ** -0.5
        Cs = C[np.ix_(sel, sel)]; Xs = X[np.ix_(sel, sel)]
        rows.append(dict(Y=Y, kernel=bridge.rmse(K, C), hist5=bridge.rmse(np.corrcoef(prev5.changes().T), C), hist1=bridge.rmse(np.corrcoef(prev1.changes().T), C),
                         kernel_univ=bridge.rmse(Ku, C), kernel_univ_ex_ante=bridge.rmse(Kx, C), delta=bridge.fit_delta(C, X, hi=5),
                         kernel_grid=bridge.rmse(np.cosh(Xs) ** -0.5, Cs), delta_grid=bridge.fit_delta(Cs, Xs, hi=5)))
    g = lambda k: [r[k] for r in rows]
    o = dict(years=len(rows), grid=[float(c.T[i]) for i in sel],
             median=dict(kernel=np.median(g('kernel')), hist5=np.median(g('hist5')), hist1=np.median(g('hist1')), kernel_univ=np.median(g('kernel_univ')), kernel_univ_ex_ante=np.median(g('kernel_univ_ex_ante')), kernel_grid=np.median(g('kernel_grid'))),
             vs_hist5=compare(g('kernel'), g('hist5')), vs_hist1=compare(g('kernel'), g('hist1')), univ_vs_specific=compare(g('kernel_univ'), g('kernel')), univ_ex_ante_vs_specific=compare(g('kernel_univ_ex_ante'), g('kernel')),
             delta_median=float(np.median(g('delta'))), delta_ci95=boot_ci(g('delta')), delta_grid_median=float(np.median(g('delta_grid'))), delta_grid_ci95=boot_ci(g('delta_grid')))
    out[n] = o; m = o['median']
    P(f"{n:7s} ({o['years']} y) RMSE kernel {m['kernel']:.3f} | hist 5y {m['hist5']:.3f} (kernel better {o['vs_hist5']['share_kernel_better']*100:.0f}%, mean diff {o['vs_hist5']['mean_diff']:+.3f} CI {np.round(o['vs_hist5']['ci95'],3)}, p {o['vs_hist5']['wilcoxon_p']:.3f}) | hist 1y {m['hist1']:.3f} (better {o['vs_hist1']['share_kernel_better']*100:.0f}%, p {o['vs_hist1']['wilcoxon_p']:.3f})")
    P(f"        block CI vs hist5 {np.round(o['vs_hist5']['ci95'],3)} (iid {np.round(o['vs_hist5']['ci95_iid'],3)}, lag-1 ac {o['vs_hist5']['lag1_autocorr']:+.2f}) | ex-ante universal tau_c: {m['kernel_univ_ex_ante']:.3f} (diff {o['univ_ex_ante_vs_specific']['mean_diff']:+.3f} CI {np.round(o['univ_ex_ante_vs_specific']['ci95'],3)})")
    P(f"        universal tau_c={tau_univ:.2f}: {m['kernel_univ']:.3f} (diff vs specific {o['univ_vs_specific']['mean_diff']:+.3f} CI {np.round(o['univ_vs_specific']['ci95'],3)}) | Delta median {o['delta_median']:.2f} CI {np.round(o['delta_ci95'],2)} | common grid {o['grid']}: RMSE {m['kernel_grid']:.3f}, Delta {o['delta_grid_median']:.2f} CI {np.round(o['delta_grid_ci95'],2)}")
results.put('e13_benchmarks', out)
# significance of the differences reported in E02 (ln T kernel) and E09 (string kernel)
E2 = results.get('e02_bridge_oos'); E9 = results.get('e09_string_comparison'); sig = {}
for n in data.CORE:
    ys = sorted(E2[n]['by_year']); k = [E2[n]['by_year'][y]['sech_half'] for y in ys]
    sig[n] = dict(vs_lnT=compare(k, [E2[n]['by_year'][y]['lnT_calibrated'] for y in ys]))
    ys9 = sorted(E9[n]['by_year']); sig[n]['vs_string'] = compare([E9[n]['by_year'][y]['bridge'] for y in ys9], [E9[n]['by_year'][y]['string'] for y in ys9])
    P(f"{n:7s} vs lnT: mean diff {sig[n]['vs_lnT']['mean_diff']:+.3f} block CI {np.round(sig[n]['vs_lnT']['ci95'],3)} (iid {np.round(sig[n]['vs_lnT']['ci95_iid'],3)}) p {sig[n]['vs_lnT']['wilcoxon_p']:.3f} ac1 {sig[n]['vs_lnT']['lag1_autocorr']:+.2f} | vs string: {sig[n]['vs_string']['mean_diff']:+.3f} block CI {np.round(sig[n]['vs_string']['ci95'],3)} (iid {np.round(sig[n]['vs_string']['ci95_iid'],3)}) p {sig[n]['vs_string']['wilcoxon_p']:.3f} ac1 {sig[n]['vs_string']['lag1_autocorr']:+.2f}")
out['significance_E02_E09'] = sig
results.put('e13_benchmarks', out)
