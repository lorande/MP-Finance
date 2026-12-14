"""E22 (paper 3). Shape invariance, stability across eras, and a contrast with Treasury maturities.
(a) Shape: quarters are split into terciles of market volatility. For each tercile, the mean of 1 - rho_ij over its
    quarters is normalized by its average over pairs. If distances contract by a common factor, the normalized
    profiles of the high- and low-volatility terciles coincide up to sampling noise. Benchmark: the same comparison
    between two random halves of the middle tercile.
(b) kappa_2 by era (1926-45, 1946-72, 1973-99, 2000-26), pair fixed effects, block-bootstrap intervals.
(c) Contrast (not used in paper 3): weekly Treasury CMT changes (3m-30y), quarters, ln(1 - rho) on ln of the mean rate volatility.
(d) Deviations: by pair and by industry, log ratio of mean distances in the high- and low-volatility terciles."""
from _common import *
from relfin import equity
rng = np.random.default_rng(22)
pan = equity.Panel(); Q = [q for q in equity.quarters(pan.dates) if len(q) >= 50]
out = dict(shape={}, eras={}, treasury={})

def kappa(Y, lv, nb=500, blk=8):
    def k(Y, lv):
        x = lv - lv.mean(); Yc = Y - Y.mean(0); return -float((x @ Yc).sum() / (x @ x) / Y.shape[1])
    n = len(lv); B = []
    for _ in range(nb):
        st = rng.integers(0, n, int(np.ceil(n / blk))); i = np.concatenate([np.arange(s, s + blk) % n for s in st])[:n]; B.append(k(Y[i], lv[i]))
    return k(Y, lv), [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))]

for L in equity.LEVELS:
    V = pan.ind[L]; full = np.isfinite(V).all(0); V = V[:, full]; iu = np.triu_indices(V.shape[1], 1)
    D1 = np.array([1 - np.corrcoef(V[q].T)[iu] for q in Q]); lv = np.array([np.log(pan.mkt[q].std() * np.sqrt(252)) for q in Q])
    yr = np.array([pan.dates[q[0]].year for q in Q])
    t = np.quantile(lv, [1 / 3, 2 / 3]); lo, mid, hi = lv <= t[0], (lv > t[0]) & (lv <= t[1]), lv > t[1]
    prof = lambda m: D1[m].mean(0) / D1[m].mean()
    c_hl = float(np.corrcoef(prof(hi), prof(lo))[0, 1]); rms_hl = float(np.sqrt(np.mean((prof(hi) - prof(lo)) ** 2)))
    im = np.where(mid)[0]; bench = []
    for _ in range(200):
        p = rng.permutation(im); a, b = p[:len(p) // 2], p[len(p) // 2:]
        ma = np.zeros(len(lv), bool); ma[a] = True; mb = np.zeros(len(lv), bool); mb[b] = True
        bench.append((np.corrcoef(prof(ma), prof(mb))[0, 1], np.sqrt(np.mean((prof(ma) - prof(mb)) ** 2))))
    bench = np.array(bench)
    s_ratio = float(D1[hi].mean() / D1[lo].mean())
    out['shape'][str(L)] = dict(corr_high_low=c_hl, rms_high_low=rms_hl, bench_corr_median=float(np.median(bench[:, 0])), bench_corr_p05=float(np.percentile(bench[:, 0], 5)),
                                bench_rms_median=float(np.median(bench[:, 1])), bench_rms_p95=float(np.percentile(bench[:, 1], 95)), distance_ratio_high_low=s_ratio,
                                vol_ratio_high_low=float(np.exp(lv[hi].mean() - lv[lo].mean())))
    o = out['shape'][str(L)]
    P(f'{L:2d} industries: high vs low vol profile corr {c_hl:.3f}, rms {rms_hl:.3f} | random halves of middle tercile: corr {o["bench_corr_median"]:.3f} (p05 {o["bench_corr_p05"]:.3f}), '
      f'rms {o["bench_rms_median"]:.3f} (p95 {o["bench_rms_p95"]:.3f}) | mean 1-rho high/low {s_ratio:.2f} for vol ratio {o["vol_ratio_high_low"]:.2f}')
    # deviations from a common contraction: log ratio of high- to low-vol distances by pair and by industry
    rr = np.log(D1[hi].mean(0) / D1[lo].mean(0)); l0 = np.log(D1.mean(0)); bb = np.polyfit(l0, rr, 1)
    nm = np.array(pan.names[L])[full]; dev = np.zeros(V.shape[1]); cnt = np.zeros(V.shape[1])
    for k, (i, j) in enumerate(zip(*iu)):
        dev[i] += rr[k] - rr.mean(); dev[j] += rr[k] - rr.mean(); cnt[i] += 1; cnt[j] += 1
    dev /= cnt; od = np.argsort(dev)
    o.update(log_ratio_mean=float(rr.mean()), log_ratio_sd=float(rr.std()), slope_on_ln_dist=float(bb[0]), corr_with_ln_dist=float(np.corrcoef(l0, rr)[0, 1]),
             dist_low=D1[lo].mean(0).tolist(), dist_high=D1[hi].mean(0).tolist(), least_contraction={nm[i]: float(dev[i]) for i in od[::-1][:5]}, most_contraction={nm[i]: float(dev[i]) for i in od[:5]})
    P(f'      log(high/low distance): mean {rr.mean():.3f}, sd across pairs {rr.std():.3f}, slope on ln(1-rho) {bb[0]:.2f}; least: ' +
      ', '.join(f'{k} {v:+.2f}' for k, v in o['least_contraction'].items()) + '; most: ' + ', '.join(f'{k} {v:+.2f}' for k, v in o['most_contraction'].items()))
    Y = np.log(np.clip(D1, 1e-4, None)); er = {}
    for a, b in [(1926, 1945), (1946, 1972), (1973, 1999), (2000, 2026)]:
        m = (yr >= a) & (yr <= b)
        if m.sum() < 16: continue
        k, c = kappa(Y[m], lv[m]); er[f'{a}-{b}'] = dict(kappa2=k, ci=c, n=int(m.sum()))
    out['eras'][str(L)] = er
    P('      kappa2 by era: ' + ' | '.join(f'{k} {v["kappa2"]:.3f} [{v["ci"][0]:.3f},{v["ci"][1]:.3f}]' for k, v in er.items()))
# (c) Treasury contrast
cv = data.load('UST'); W = cv.weekly(); Z = W.Z; D = W.dates; dZ = np.diff(Z, axis=0); dD = D[1:]
ok = np.isfinite(dZ).all(1); dZ, dD = dZ[ok], dD[ok]
qk = np.array([d.year * 4 + (d.month - 1) // 3 for d in dD]); iu = np.triu_indices(dZ.shape[1], 1); Yt, lt, yt = [], [], []
for k in np.unique(qk):
    m = qk == k
    if m.sum() < 10: continue
    r = dZ[m]; Yt.append(np.log(np.clip(1 - np.corrcoef(r.T)[iu], 1e-4, None))); lt.append(np.log(r.std(0).mean() * np.sqrt(52))); yt.append(dD[m][0].year)
Yt, lt, yt = np.array(Yt), np.array(lt), np.array(yt)
for nm, m in [('1993-2026', yt >= 1993), ('1993-2008', (yt >= 1993) & (yt <= 2008)), ('2016-2026', yt >= 2016)]:
    k, c = kappa(Yt[m], lt[m]); out['treasury'][nm] = dict(kappa2=k, ci=c, n=int(m.sum()))
    P(f'Treasury CMT {nm}: kappa2 vs rate vol {k:.3f} [{c[0]:.3f},{c[1]:.3f}] ({m.sum()} quarters)')
results.put('e22_contraction_shape', out)
