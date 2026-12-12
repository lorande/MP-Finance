"""Figures for Paper 2: sample vs kernel-implied principal components (pooled over test years, weekly changes)."""
import os, sys, datetime as dt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from relfin import data, bridge, policy
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
for ax, n in zip(axs, data.CORE):
    c = data.load(n).weekly(); y0 = data.MARKETS[n]['start']; cs = c.between(dt.date(y0 + 5, 1, 1), dt.date(2026, 12, 31)); T = c.T
    S = np.cov(cs.changes().T); s = np.sqrt(np.diag(S)); tc = policy.tau_c(c.policy, dt.date(2026, 12, 31), start=dt.date(y0 + 5, 1, 1))
    Sk = np.outer(s, s) * bridge.kernel(T, tc)
    for M, ls, lab in [(S, '-', 'sample'), (Sk, '--', 'kernel')]:
        ev, V = np.linalg.eigh(M); V = V[:, ::-1]
        for i, col in enumerate(['#1f4e79', '#b03a2e', '#196f3d']):
            v = V[:, i] * np.sign(V[-1, i] if i != 2 else V[len(T) // 2, i])
            ax.plot(np.log(T), v, ls, color=col, lw=1.1, label=f'PC{i+1} {lab}' if n == 'DI' else None)
    ax.set_xticks(np.log([.25, 1, 5, 10])); ax.set_xticklabels(['3m', '1y', '5y', '10y']); ax.set_title(n, fontsize=9); ax.axhline(0, color='k', lw=0.4)
axs[0].set_ylabel('loading'); fig.legend(loc='lower center', ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, 'fig1_pca.pdf')); print('ok')
