"""E14 (paper 2). Forward rates from zero rates and the bridge kernel.
Discrete forwards between grid nodes: f_i = (T_{i+1} y_{i+1} - T_i y_i)/(T_{i+1} - T_i); Sigma_f = J Sigma_z J^T.
For each year Y (weekly changes), conditional on the zero-rate volatilities of year Y:
  predicted forward vols and forward correlations from (a) the bridge kernel (tau_c from 12 prior years of policy),
  (b) one factor (rho = 1), (c) the historical zero correlation matrix of the previous 5 years,
  (d) the historical forward correlation matrix of the previous 5 years (correlations only);
fully out of sample variant: zero vols of year Y-1.
Errors: mean absolute relative error of forward vols; RMSE of forward correlations. Bootstrap over years in 3-year blocks."""
from _common import *
rng = np.random.default_rng(14)

def block_ci(x, blk=3, B=4000):
    x = np.asarray(x); n = len(x); s = []
    for _ in range(B):
        st = rng.integers(0, n, int(np.ceil(n / blk))); idx = np.concatenate([np.arange(k, k + blk) % n for k in st])[:n]; s.append(x[idx].mean())
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def cov_to_corr(S):
    d = np.sqrt(np.diag(S)); return S / np.outer(d, d)

out = {}
for n in data.CORE:
    c = weekly(n); y0 = data.MARKETS[n]['start']; T = c.T; J = hjm.jacobian(T); rows = []
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y); prev5 = c.between(dt.date(Y - 5, 1, 1), dt.date(Y - 1, 12, 31)); prev1 = c.year(Y - 1)
        if len(cy.Z) < 30 or len(prev5.Z) < 100 or len(prev1.Z) < 30: continue
        w = cy.changes(); s = w.std(0) * np.sqrt(52); s_prev = prev1.changes().std(0) * np.sqrt(52)
        Sf_obs = J @ (np.cov(w.T) * 52) @ J.T; vf_obs = np.sqrt(np.diag(Sf_obs)); Rf_obs = cov_to_corr(Sf_obs)
        tc = tau_before(c, Y); K = bridge.kernel(T, tc); Ch = np.corrcoef(prev5.changes().T)
        wp = prev5.changes(); Rf_hist = cov_to_corr(J @ np.cov(wp.T) @ J.T)
        pred = {'bridge': np.outer(s, s) * K, 'one_factor': np.outer(s, s), 'hist_zero_corr': np.outer(s, s) * Ch}
        r = dict(Y=Y)
        for k, Sz in pred.items():
            Sf = J @ Sz @ J.T; r[f'vol_{k}'] = float(np.mean(abs(np.sqrt(np.diag(Sf)) / vf_obs - 1)))
            if k != 'one_factor': r[f'corr_{k}'] = bridge.rmse(cov_to_corr(Sf), Rf_obs)
        r['corr_hist_fwd_corr'] = bridge.rmse(Rf_hist, Rf_obs)
        Sf_ex = J @ (np.outer(s_prev, s_prev) * K) @ J.T; Sf_1x = J @ np.outer(s_prev, s_prev) @ J.T
        r['vol_bridge_ex_ante'] = float(np.mean(abs(np.sqrt(np.diag(Sf_ex)) / vf_obs - 1))); r['vol_one_factor_ex_ante'] = float(np.mean(abs(np.sqrt(np.diag(Sf_1x)) / vf_obs - 1)))
        r['vol_naive_prev_fwd'] = float(np.mean(abs(np.sqrt(np.diag(J @ (np.cov(prev1.changes().T) * 52) @ J.T)) / vf_obs - 1)))
        rows.append(r)
    g = lambda k: np.array([r[k] for r in rows]); med = lambda k: float(np.median(g(k)))
    o = dict(years=len(rows), first=rows[0]['Y'], last=rows[-1]['Y'], forward_tenors=[f'{T[i]:g}-{T[i+1]:g}' for i in range(len(T) - 1)],
             median={k: med(k) for k in rows[0] if k != 'Y'},
             diff_vol_bridge_vs_one_factor=dict(mean=float((g('vol_bridge') - g('vol_one_factor')).mean()), ci95=block_ci(g('vol_bridge') - g('vol_one_factor'))),
             diff_vol_bridge_vs_hist_zero_corr=dict(mean=float((g('vol_bridge') - g('vol_hist_zero_corr')).mean()), ci95=block_ci(g('vol_bridge') - g('vol_hist_zero_corr'))),
             diff_corr_bridge_vs_hist_fwd=dict(mean=float((g('corr_bridge') - g('corr_hist_fwd_corr')).mean()), ci95=block_ci(g('corr_bridge') - g('corr_hist_fwd_corr'))),
             diff_vol_ex_ante_bridge_vs_naive=dict(mean=float((g('vol_bridge_ex_ante') - g('vol_naive_prev_fwd')).mean()), ci95=block_ci(g('vol_bridge_ex_ante') - g('vol_naive_prev_fwd'))),
             share_bridge_beats_one_factor=float(np.mean(g('vol_bridge') < g('vol_one_factor'))), by_year=rows)
    out[n] = o; m = o['median']
    P(f"{n:7s} {o['first']}-{o['last']}: fwd-vol error bridge {m['vol_bridge']*100:.1f}% | one factor {m['vol_one_factor']*100:.1f}% | hist zero corr {m['vol_hist_zero_corr']*100:.1f}% (diff {o['diff_vol_bridge_vs_hist_zero_corr']['mean']*100:+.1f} CI {np.round(np.array(o['diff_vol_bridge_vs_hist_zero_corr']['ci95'])*100,1)})")
    P(f"         fwd-corr RMSE bridge {m['corr_bridge']:.3f} | hist zero corr {m['corr_hist_zero_corr']:.3f} | hist fwd corr {m['corr_hist_fwd_corr']:.3f} (diff {o['diff_corr_bridge_vs_hist_fwd']['mean']:+.3f} CI {np.round(o['diff_corr_bridge_vs_hist_fwd']['ci95'],3)}) | ex ante vols: bridge {m['vol_bridge_ex_ante']*100:.1f}% one factor {m['vol_one_factor_ex_ante']*100:.1f}% naive prev fwd {m['vol_naive_prev_fwd']*100:.1f}%")
results.put('e14_forwards', out)
