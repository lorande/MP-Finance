"""E04. (a) Mehler: Corr(H2) = Corr(H1)^2 for Gaussian overlap; (b) CLT: excess kurtosis ~ 1/A(T).
Weekly changes standardized by a 26-week rolling vol."""
from _common import *
rng = np.random.default_rng(1); out = {}
for n in data.MARKETS:
    c = weekly(n); y0 = data.MARKETS[n]['start']; cs = c.between(dt.date(y0, 1, 1), dt.date(2026, 12, 31))
    u = stats.standardize_rolling(cs.changes()); T = c.T
    tc = policy.tau_c(c.policy, dt.date(2026, 12, 31), start=dt.date(y0, 1, 1))
    c1 = bridge.upper(np.corrcoef(u.T)); c2 = bridge.upper(np.corrcoef((u ** 2 - 1).T)); r = c2 / c1 ** 2
    mk = bridge.pair_masks(T)
    ku = np.mean(u ** 4, axis=0) - 3; a = clock.A(T, tc); m = ku > 0
    slope = np.polyfit(np.log(a[m]), np.log(ku[m]), 1)[0] if m.sum() >= 3 else np.nan
    B = []
    for _ in range(300):
        ii = stats.block_indices(len(u), 26, rng); k = np.mean(u[ii] ** 4, axis=0) - 3; mm = k > 0
        if mm.sum() >= 3: B.append(np.polyfit(np.log(a[mm]), np.log(k[mm]), 1)[0])
    out[n] = dict(tau_c=tc, mehler_median=np.median(r), mehler_short=np.median(r[mk['short']]) if mk['short'].any() else None,
                  mehler_mixed=np.median(r[mk['mixed']]) if mk['mixed'].any() else None, mehler_long=np.median(r[mk['long']]) if mk['long'].any() else None,
                  kurtosis_by_tenor=ku, kurt_slope_lnA=slope, kurt_slope_p05=np.percentile(B, 5), kurt_slope_p95=np.percentile(B, 95))
    o = out[n]; f = lambda v: 'n/a' if v is None else f'{v:.2f}'
    P(f"{n:9s} Mehler median {o['mehler_median']:.2f} (short {f(o['mehler_short'])}, mixed {f(o['mehler_mixed'])}, long {f(o['mehler_long'])}) | kurtosis slope on ln A {o['kurt_slope_lnA']:.2f} [{o['kurt_slope_p05']:.2f},{o['kurt_slope_p95']:.2f}]")
results.put('e04_mehler_clt', out)
