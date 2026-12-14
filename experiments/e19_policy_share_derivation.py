"""E19 (paper 4). Derivation check for the law R^2(T) ~ 1/(1 + chi A(T)), DI 2018-26.
With Delta y = Delta E + Delta pi, the R^2 of yield changes on survey revisions is exactly
    R^2 = (1 + gamma)^2 / (1 + v_pi/v_E + 2 gamma),   gamma = cov(Delta E, Delta pi) / v_E,
so R^2 = 1/(1 + chi A) holds exactly when gamma = 0 and v_pi/v_E = chi A(T). The proportionality follows if
(i) the premium is proportional to sqrt(A(T)) with a common random scale  -> v_pi ~ A(T);
(ii) the variance of policy news is flat across maturities                 -> v_E constant.
We measure gamma, the exponents of v_pi, v_E and v_pi/v_E in A(T) for several horizons h,
chi(h) (h in years), the exponent of chi in h, and the growth of revision and premium-change volatility with h.
Intervals: 95% circular block bootstrap over the weekly change index (52-week blocks), the same resampled
dates for every horizon."""
from _common import *
from scipy.optimize import least_squares
from relfin import premium
rng = np.random.default_rng(19)
H = [1, 2, 4, 8, 13, 26]

def slope(x, y): return float(np.polyfit(np.log(x), np.log(y), 1)[0])

D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; T, Y, E = T[k], Y[:, k], E[:, k]
tc = policy.tau_c(data.load('DI').policy, dt.date(2026, 12, 31), start=dt.date(2018, 1, 1)); A = clock.A(T, tc)
CH = {h: (Y[h:] - Y[:-h], E[h:] - E[:-h]) for h in H}
nmin = len(D) - max(H)

def stats(idx=None):
    o = {}
    for h in H:
        dY, dE = CH[h]
        if idx is not None: dY, dE = dY[idx], dE[idx]
        dP = dY - dE; vP, vE = dP.var(0), dE.var(0)
        g = np.array([np.cov(dE[:, i], dP[:, i])[0, 1] for i in range(len(T))]) / dE.var(0, ddof=1)
        r2 = np.array([np.corrcoef(dY[:, i], dE[:, i])[0, 1] ** 2 for i in range(len(T))])
        chi_r2 = least_squares(lambda p: np.log(1 / (1 + p[0] * A)) - np.log(r2), [0.3], bounds=([0], [np.inf])).x[0]
        chi_ratio = float(np.exp(np.mean(np.log(vP / vE / A))))
        o[h] = dict(gamma=g, r2=r2, r2_exact=(1 + g) ** 2 / (1 + (vP / vE) + 2 * g), b_vP=slope(A, vP), b_vE=slope(A, vE),
                    b_ratio=slope(A, vP / vE), chi_r2=float(chi_r2), chi_ratio=chi_ratio,
                    chi_ratio_hy=chi_ratio * h / 52, chi_r2_hy=float(chi_r2) * h / 52)
    o['chi_exp_ratio'] = slope(H, [o[h]['chi_ratio'] for h in H]); o['chi_exp_r2'] = slope(H, [o[h]['chi_r2'] for h in H])
    return o

def bidx():
    st = rng.integers(0, nmin, int(np.ceil(nmin / 52))); return np.concatenate([np.arange(k, k + 52) % nmin for k in st])[:nmin]

S = stats(); B = [stats(bidx()) for _ in range(500)]
ci = lambda f: [float(np.percentile([f(b) for b in B], 2.5)), float(np.percentile([f(b) for b in B], 97.5))]
P(f'DI 2018-26, {len(D)} weekly surveys, maturities {np.round(T, 2).tolist()} y, tau_c {tc:.2f} y')
out = {}
for h in H:
    s = S[h]
    o = dict(gamma=s['gamma'].tolist(), r2=s['r2'].tolist(), r2_exact_check=float(np.max(np.abs(s['r2'] - s['r2_exact']))),
             b_vP=s['b_vP'], b_vE=s['b_vE'], b_ratio=s['b_ratio'], b_ratio_ci95=ci(lambda b: b[h]['b_ratio']),
             chi_r2=s['chi_r2'], chi_ratio=s['chi_ratio'], chi_ratio_hy=s['chi_ratio_hy'], chi_ratio_hy_ci95=ci(lambda b: b[h]['chi_ratio_hy']),
             chi_r2_hy=s['chi_r2_hy'])
    out[f'h{h}w'] = o
    P(f'h={h:2d}w: gamma {np.round(s["gamma"], 2).tolist()} (exact-formula check {o["r2_exact_check"]:.1e}) | v_pi ~ A^{s["b_vP"]:.2f} | v_E ~ A^{s["b_vE"]:+.2f} | '
      f'ratio ~ A^{s["b_ratio"]:.2f} [{o["b_ratio_ci95"][0]:.2f},{o["b_ratio_ci95"][1]:.2f}] | chi(ratio) h(y) {s["chi_ratio_hy"]:.3f} '
      f'[{o["chi_ratio_hy_ci95"][0]:.3f},{o["chi_ratio_hy_ci95"][1]:.3f}] | chi(R2) {s["chi_r2"]:.2f}')
ce = dict(ratio=S['chi_exp_ratio'], ratio_ci95=ci(lambda b: b['chi_exp_ratio']), r2=S['chi_exp_r2'], r2_ci95=ci(lambda b: b['chi_exp_r2']))
P(f'exponent of chi in h: from ratio {ce["ratio"]:.2f} [{ce["ratio_ci95"][0]:.2f},{ce["ratio_ci95"][1]:.2f}] | from R2 fit {ce["r2"]:.2f} [{ce["r2_ci95"][0]:.2f},{ce["r2_ci95"][1]:.2f}]')
grow = {}
for i, t in enumerate(T):
    grow[f'{t:.2f}'] = dict(sd_E_vs_h=slope(H, [CH[h][1][:, i].std() for h in H]), sd_pi_vs_h=slope(H, [(CH[h][0][:, i] - CH[h][1][:, i]).std() for h in H]))
gE = np.median([g['sd_E_vs_h'] for g in grow.values()]); gP = np.median([g['sd_pi_vs_h'] for g in grow.values()])
P(f'median over maturities: sd(survey revisions) ~ h^{gE:.2f}, sd(premium changes) ~ h^{gP:.2f}  (random walk: 0.5)')
results.put('e19_policy_share_derivation', dict(tau_c=float(tc), maturities=T.tolist(), by_h=out, chi_exponent=ce, vol_growth=grow,
                                                median_growth=dict(E=float(gE), pi=float(gP))))
