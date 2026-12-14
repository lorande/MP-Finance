"""E20 (paper 3). Contraction of correlation distances with market volatility, US industry portfolios 1926-2026.
For every level of aggregation (5, 12, 17, 30, 49 industries) and calendar quarter w:
  y_ijw = ln(1 - rho_ijw).
Common contraction: y_ijw = a_ij + delta_w + noise, with delta_w = -2 kappa ln sigma_m,w + u_w.
(a) kappa: slope of y on ln sigma_m with pair fixed effects; pair-specific slopes and their dispersion.
(b) homogeneity: variance of the pair x quarter interaction (residual after pair and quarter effects)
    relative to the sampling variance of ln(1 - rho_hat), estimated by a within-quarter block bootstrap.
(c) share of the common quarter effect explained by ln sigma_m.
(d) accounting identity: with D the mean cross-sectional dispersion variance around the equal-weight index and
    sbar^2 the mean variance, 1 - rho_tilde = D / ((1 - 1/N) sbar^2) exactly, where
    rho_tilde = sum_{i!=j} s_i s_j rho_ij / ((N-1) sum_i s_i^2) (the mean correlation when volatilities are equal); hence kappa_tilde_2 = 2 (eta_s - eta_D), with eta_s, eta_D the elasticities of sbar and sqrt(D)
    with respect to sigma_m. Compared with the pair-level kappa_2.
(e) participation ratio N_eff = N^2 / (N + 2 sum_{i<j} rho_ij^2): under the contraction d rho/d ln sigma = kappa (1 - rho), so
    d ln N_eff / d ln sigma = -4 kappa sum rho(1-rho) / (N + 2 sum rho^2) exactly; averaged over quarters and compared with the measured slope."""
from _common import *
from relfin import equity
rng = np.random.default_rng(20)
pan = equity.Panel(); Q = equity.quarters(pan.dates)
out = {}

def boot_var(R, B=40, blk=5):
    n = len(R); iu = np.triu_indices(R.shape[1], 1); ys = []
    for _ in range(B):
        st = rng.integers(0, n - blk + 1, int(np.ceil(n / blk))); i = np.concatenate([np.arange(k, k + blk) for k in st])[:n]
        ys.append(np.log(np.clip(1 - np.corrcoef(R[i].T)[iu], 1e-4, None)))
    return np.var(ys, 0)

for L in equity.LEVELS:
    V = pan.ind[L]; full = np.isfinite(V).all(0)          # use industries with no missing data in the whole sample
    rows, Y, NV = [], [], []
    for q in Q:
        R = V[q][:, full]; m = pan.mkt[q]
        if len(q) < 50: continue
        s = equity.window_stats(R, m); iu = np.triu_indices(R.shape[1], 1)
        Y.append(np.log(np.clip(1 - s['C'][iu], 1e-4, None))); NV.append(boot_var(R))
        rows.append((pan.dates[q[0]], np.log(s['sig_m']), np.log(s['var_mean']) / 2, np.log(s['disp']) / 2, 4 * np.sum(s['C'][iu] * (1 - s['C'][iu])) / (R.shape[1] + 2 * np.sum(s['C'][iu] ** 2)), np.log(equity.n_eff(s['C']))))
    Y = np.array(Y); NV = np.array(NV); lv = np.array([r[1] for r in rows]); nq, npair = Y.shape
    # (a) common slope with pair FE, pair slopes
    Yc = Y - Y.mean(0); x = lv - lv.mean(); b_common = float((x @ Yc).sum() / (x @ x) / npair)
    b_pair = (x @ Yc) / (x @ x)
    # (b) two-way decomposition
    delta = Yc.mean(1); inter = Yc - delta[:, None]
    v_inter = float(inter.var()); v_noise = float(NV.mean()); v_time = float(delta.var()); v_tot = float(Yc.var())
    # (c) delta on ln sigma_m
    r2 = float(np.corrcoef(lv, delta)[0, 1] ** 2)
    # (d) identity
    lss, lsd = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    eta_s = float(np.polyfit(lv, lss, 1)[0]); eta_D = float(np.polyfit(lv, lsd, 1)[0]); k2_pred = 2 * (eta_s - eta_D)
    lmr = np.log(1 - np.mean(1 - np.exp(Y), 1)); k2_mean = -float(np.polyfit(lv, lmr, 1)[0])
    ln_nef = np.array([r[5] for r in rows]); e_nef = float(np.polyfit(lv, ln_nef, 1)[0])
    fq = np.array([r[4] for r in rows])
    # bootstrap over quarters (blocks of 8 quarters) for kappa and identity
    B = []
    for _ in range(500):
        st = rng.integers(0, nq, int(np.ceil(nq / 8))); i = np.concatenate([np.arange(k, k + 8) % nq for k in st])[:nq]
        xi = lv[i] - lv[i].mean(); Yi = Y[i] - Y[i].mean(0)
        kb = -(xi @ Yi).sum() / (xi @ xi) / npair; nb = np.polyfit(lv[i], ln_nef[i], 1)[0]
        B.append(((xi @ Yi).sum() / (xi @ xi) / npair, np.polyfit(lv[i], lsd[i], 1)[0], nb, np.polyfit(lv[i], lss[i], 1)[0], nb - (-kb * fq[i].mean())))
    B = np.array(B); ci = lambda k: [float(np.percentile(B[:, k], 2.5)), float(np.percentile(B[:, k], 97.5))]
    o = dict(n_ind=int(full.sum()), n_quarters=nq, first=str(rows[0][0]), kappa2=-b_common, kappa2_ci=[-ci(0)[1], -ci(0)[0]],
             pair_slope_median=float(np.median(-b_pair)), pair_slope_iqr=[float(np.percentile(-b_pair, 25)), float(np.percentile(-b_pair, 75))],
             share_time=v_time / v_tot, share_inter=v_inter / v_tot, inter_over_noise=v_inter / v_noise, r2_delta_on_vol=r2,
             eta_s=eta_s, eta_s_ci=ci(3), eta_D=eta_D, eta_D_ci=ci(1), kappa2_identity=float(k2_pred), kappa2_mean_rho=k2_mean, mean_rho=float(np.mean(1 - np.exp(Y))),
             elasticity_neff=e_nef, elasticity_neff_ci=ci(2))
    # N_eff implied by the contraction: exact local formula averaged over quarters, and equicorrelation approximation
    o['series'] = dict(quarter=[str(r[0]) for r in rows], ln_sigma_m=lv.tolist(), quarter_effect=(delta + Y.mean()).tolist()); o['pair_slopes'] = (-b_pair).tolist()
    rb = o['mean_rho']; Nn = o['n_ind']; o['elasticity_neff_implied_equicorr'] = float(-2 * (Nn - 1) * rb * (1 - rb) * o['kappa2'] / (1 + (Nn - 1) * rb ** 2))
    o['elasticity_neff_implied'] = float(-o['kappa2'] * np.mean([r[4] for r in rows])); o['neff_gap'] = o['elasticity_neff'] - o['elasticity_neff_implied']; o['neff_gap_ci'] = ci(4)
    out[str(L)] = o
    P(f'{L:2d} industries ({o["n_ind"]} complete), {nq} quarters from {o["first"]}: kappa2 = -dln(1-rho)/dln sigma_m = {o["kappa2"]:.3f} '
      f'[{o["kappa2_ci"][0]:.3f},{o["kappa2_ci"][1]:.3f}] | pair slopes median {o["pair_slope_median"]:.3f} IQR [{o["pair_slope_iqr"][0]:.3f},{o["pair_slope_iqr"][1]:.3f}]')
    P(f'     variance shares of ln(1-rho) within pairs: common quarter effect {o["share_time"]:.2f}, interaction {o["share_inter"]:.2f}; '
      f'interaction / sampling noise {o["inter_over_noise"]:.2f}; R2 of quarter effect on ln sigma_m {r2:.2f}')
    P(f'     identity: eta_s {eta_s:.2f} [{o["eta_s_ci"][0]:.2f},{o["eta_s_ci"][1]:.2f}], eta_D {eta_D:.2f} [{o["eta_D_ci"][0]:.2f},{o["eta_D_ci"][1]:.2f}] -> 2(eta_s-eta_D) {k2_pred:.3f} (pair-level {o["kappa2"]:.3f}; on mean rho {k2_mean:.3f}) | dln N_eff/dln sigma_m {e_nef:.2f} (implied by kappa2: exact {o["elasticity_neff_implied"]:.2f}, equicorrelation {o["elasticity_neff_implied_equicorr"]:.2f}; measured minus exact {o["neff_gap"]:+.2f} [{o["neff_gap_ci"][0]:+.2f},{o["neff_gap_ci"][1]:+.2f}]), mean rho {o["mean_rho"]:.2f}')
results.put('e20_contraction_law', out)
