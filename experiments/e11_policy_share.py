"""E11 (DI 2018-26, Focus). Share of curve variance that is policy news, phi(T) = var(dE)/var(dY), and its laws:
phi = 1/(1 + chi A(T)) (empirical, 1 parameter); anchoring of survey expectations sigma_E = s0 tau_m (1 - e^{-T/tau_m})/T."""
from _common import *
from scipy.optimize import least_squares
from relfin import premium
D, T, Pm, Y, E = premium.di_2018_2026(); k = T <= 5; T, Y, E = T[k], Y[:, k], E[:, k]
tc = policy.tau_c(data.load('DI').policy, dt.date(2026, 12, 31), start=dt.date(2018, 1, 1)); out = dict(tau_c=tc, T=T)
for h in [4, 13]:
    dE = E[h:] - E[:-h]; dY = Y[h:] - Y[:-h]; sE, sY = dE.std(0), dY.std(0); phi = sE ** 2 / sY ** 2
    beta = np.array([np.cov(dY[:, i], dE[:, i])[0, 1] / np.var(dE[:, i]) for i in range(len(T))])
    rq = least_squares(lambda p: np.log(1 / (1 + p[0] * clock.A(T, tc))) - np.log(phi), [0.3])
    B = lambda t: t * (1 - np.exp(-T / t)) / T
    rv = least_squares(lambda p: p[0] * B(np.exp(p[1])) / sE - 1, [sE[0], np.log(3)])
    out[f'h{h}w'] = dict(sigma_E=sE, sigma_Y=sY, phi=phi, beta=beta, chi=float(rq.x[0]), phi_rmse_log=float(np.sqrt(np.mean(rq.fun ** 2))),
                         tau_m=float(np.exp(rv.x[1])), anchoring_rmse=float(np.sqrt(np.mean(rv.fun ** 2))))
    o = out[f'h{h}w']
    P(f'{h:2d}-week changes: phi {np.round(phi,2)} | beta {np.round(beta,2)} | chi {o["chi"]:.2f} (log RMSE {o["phi_rmse_log"]:.3f}) | anchoring tau_m {o["tau_m"]:.1f} y (err {o["anchoring_rmse"]*100:.1f}%)')
results.put('e11_policy_share', out)
