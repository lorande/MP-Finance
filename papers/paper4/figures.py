"""Figures for Paper 4 (survey-based term premia), from results/results.json (E10, E11, E16, E18, E19)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.ticker; import matplotlib.pyplot as plt
from relfin import results, clock
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
S = results.get('e16_premium_stats')['by_set']; labs = list(S)
fig, ax = plt.subplots(figsize=(5.2, 2.6)); y = np.arange(len(labs))
for off, key, col, nm in [(-0.13, 'delta_reg', '#1f4e79', 'regression on $T_L$'), (0.13, 'delta_corr', '#b03a2e', 'correlations')]:
    v = np.array([S[l][key] for l in labs]); lo = np.array([S[l][key + '_ci'][0] for l in labs]); hi = np.array([S[l][key + '_ci'][1] for l in labs])
    ax.errorbar(v, y + off, xerr=[v - lo, hi - v], fmt='o', ms=3, color=col, lw=0.9, label=nm)
ax.axvline(0.5, color='k', lw=0.6, ls=':'); ax.set_yticks(y); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.set_xscale('log'); ax.set_xlim(0.1, 8)
ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0.1', '0.25', '0.5', '1', '2', '4', '8']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r'premium exponent $\Delta_\pi$ (95% block-bootstrap interval)'); ax.legend(frameon=False, fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_delta_pi.pdf')); plt.close(fig)
E = results.get('e11_policy_share'); T = np.array(E['T']); tc = E['tau_c']; g = np.linspace(0.08, 5, 200)
F = results.get('e18_premium_final')['phi_vs_r2']; D19 = results.get('e19_policy_share_derivation')['by_h']
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
for h, col in [('h4w', '#1f4e79'), ('h13w', '#b03a2e')]:
    axs[0].plot(T, E[h]['phi'], 'o', color=col, ms=4, label=f"{h[1:-1]}-week changes"); axs[0].plot(g, 1 / (1 + E[h]['chi'] * clock.A(g, tc)), '-', color=col, lw=1)
    axs[1].plot(T, D19[h]['r2'], 'o', color=col, ms=4, label=f"{h[1:-1]}-week changes"); axs[1].plot(g, 1 / (1 + F[h]['R2']['chi'] * clock.A(g, tc)), '-', color=col, lw=1)
for ax, yl in zip(axs, [r'$\varphi(T)$ = var(survey) / var(DI)', r'$R^2(T)$ of DI changes on survey revisions']):
    ax.set_xscale('log'); ax.set_xticks([.25, .5, 1, 2, 5]); ax.set_xticklabels(['3m', '6m', '1y', '2y', '5y']); ax.set_ylim(0, 1.15)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel('maturity'); ax.set_ylabel(yl)
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_policy_share.pdf')); print('ok')
