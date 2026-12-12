"""E03. Delta from adjacent pairs (|zeta_ij| < 0.4) vs distant pairs (> 0.8), full test sample, block bootstrap 10-90%."""
from _common import *
rng = np.random.default_rng(3); out = {}
for n in data.MARKETS:
    c = weekly(n); y0 = data.MARKETS[n]['start']; cs = c.between(dt.date(y0, 1, 1), dt.date(2026, 12, 31))
    w = cs.changes(); tc = policy.tau_c(c.policy, dt.date(2026, 12, 31), start=dt.date(y0, 1, 1))
    X = clock.zeta_dist(c.T, tc); x = bridge.upper(X); loc, tail = x < 0.4, x > 0.8
    if loc.sum() < 2 or tail.sum() < 2: continue
    C = np.corrcoef(w.T); B = []
    for _ in range(300):
        ii = stats.block_indices(len(w), 13, rng); Cb = np.corrcoef(w[ii].T)
        B.append((bridge.fit_delta(Cb, X, mask=loc), bridge.fit_delta(Cb, X, mask=tail)))
    B = np.array(B)
    out[n] = dict(tau_c=tc, local=bridge.fit_delta(C, X, mask=loc), local_p10=np.percentile(B[:, 0], 10), local_p90=np.percentile(B[:, 0], 90), n_local=int(loc.sum()),
                  tail=bridge.fit_delta(C, X, mask=tail), tail_p10=np.percentile(B[:, 1], 10), tail_p90=np.percentile(B[:, 1], 90), n_tail=int(tail.sum()))
    o = out[n]; P(f"{n:9s} local {o['local']:.2f} [{o['local_p10']:.2f}-{o['local_p90']:.2f}] (n={o['n_local']}) | tail {o['tail']:.2f} [{o['tail_p10']:.2f}-{o['tail_p90']:.2f}] (n={o['n_tail']})")
results.put('e03_delta_local_tail', out)
