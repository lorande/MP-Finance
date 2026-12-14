"""E19 (paper 4). Derivation check for the law R^2(T) = 1/(1 + chi A(T)), DI 2018-26.
If rate changes = survey revisions + premium changes and the two are weakly correlated,
R^2 ~ 1/(1 + v_pi/v_E). The law follows if v_pi/v_E is proportional to A(T):
(i) premium level proportional to sqrt(A(T)) with a common random scale  -> v_pi ~ A(T);
(ii) variance of policy news flat across maturities                       -> v_E constant.
We measure the exponents of v_pi, v_E and v_pi/v_E in A(T) for several horizons h,
the implied chi(h), and the growth of survey-revision and premium-change volatility with h."""
from _common import *
from scipy.optimize import least_squares
from relfin import premium
rng = np.random.default_rng(19)
H = [1, 2, 4, 8, 13, 26]

def bb(n, blk):
    st = rng.integers(0, n, int(np.ceil(n / blk))); return np.concatenate([np.arange(k, k + blk) % n for k in st])[:n]

def slope(x, y): return float(np.polyfit(np.log(x), np.log(y), 1)[0])

def stats_h(Y, E, T, tc, h, boot=False):
    dY = Y[h:] - Y[:-h]; dE = E[h:] - E[:-h]
    if boot: i = bb(len(dY), 52); dY, dE = dY[i], dE[i]   # resample changes, never levels
    dP = dY - dE; A = clock.A(T, tc)
    vP, vE = dP.var(0), dE.var(0)
    r2 = np.array([np.corrcoef(dY[:, i], dE[:, i])[0, 1] ** 2 for i in range(len(T))])
    chi = least_squares(lambda p: np.log(1 / (1 + p[0] * A)) - np.log(r2), [0.3], bounds=([0], [np.inf])).x[0]
    chi_r = float(np.exp(np.mean(np.log(vP / vE / A))))   # chi read directly from v_pi/v_E = chi A
    return dict(b_vP=slope(A, vP), b_vE=slope(A, vE), b_ratio=slope(A, vP / vE), chi=float(chi), chi_h=float(chi * h),
                chi_ratio=chi_r, chi_ratio_h=chi_r * h)

D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; T, Y, E = T[k], Y[:, k], E[:, k]
tc = policy.tau_c(data.load('DI').policy, dt.date(2026, 12, 31), start=dt.date(2018, 1, 1))
P(f'DI 2018-26, {len(D)} weekly surveys, maturities {np.round(T, 2).tolist()} y, tau_c {tc:.2f} y')
out = {}
for h in H:
    s = stats_h(Y, E, T, tc, h)
    B = [stats_h(Y, E, T, tc, h, True) for _ in range(500)]
    for key in ['b_vP', 'b_vE', 'b_ratio', 'chi_h', 'chi_ratio_h']:
        s[key + '_ci90'] = [float(np.percentile([b[key] for b in B], 5)), float(np.percentile([b[key] for b in B], 95))]
    out[f'h{h}w'] = s
    P(f'h={h:2d}w: v_pi ~ A^{s["b_vP"]:.2f} | v_E ~ A^{s["b_vE"]:+.2f} | ratio ~ A^{s["b_ratio"]:.2f} '
      f'[{s["b_ratio_ci90"][0]:.2f},{s["b_ratio_ci90"][1]:.2f}] | chi(R2) {s["chi"]:.2f}, x h {s["chi_h"]:.1f} [{s["chi_h_ci90"][0]:.1f},{s["chi_h_ci90"][1]:.1f}] | chi(ratio) x h {s["chi_ratio_h"]:.1f} [{s["chi_ratio_h_ci90"][0]:.1f},{s["chi_ratio_h_ci90"][1]:.1f}]')
# growth of volatility with horizon, by maturity
grow = {}
for i, t in enumerate(T):
    sE = [np.std(E[h:, i] - E[:-h, i]) for h in H]; sP = [np.std((Y[h:, i] - E[h:, i]) - (Y[:-h, i] - E[:-h, i])) for h in H]
    grow[f'{t:.2f}'] = dict(sd_E_vs_h=slope(H, sE), sd_pi_vs_h=slope(H, sP))
gE = np.median([g['sd_E_vs_h'] for g in grow.values()]); gP = np.median([g['sd_pi_vs_h'] for g in grow.values()])
P(f'median over maturities: sd(survey revisions) ~ h^{gE:.2f}, sd(premium changes) ~ h^{gP:.2f}  (random walk: 0.5)')
results.put('e19_policy_share_derivation', dict(tau_c=float(tc), by_h=out, vol_growth=grow, median_growth=dict(E=float(gE), pi=float(gP))))
