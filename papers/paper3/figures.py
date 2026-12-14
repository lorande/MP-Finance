"""Figures for Paper 3 (contraction of correlation distances), from results/results.json (E20, E22)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from relfin import results
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
E20 = results.get('e20_contraction_law'); E22 = results.get('e22_contraction_shape')
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
s = E20['12']['series']; x = np.array(s['ln_sigma_m']); y = np.array(s['quarter_effect']); yr = np.array([int(q[:4]) for q in s['quarter']])
cols = {(1926, 1945): '#b03a2e', (1946, 1972): '#7d6608', (1973, 1999): '#1f4e79', (2000, 2026): '#117864'}
for (a, b), c in cols.items():
    m = (yr >= a) & (yr <= b); axs[0].plot(np.exp(x[m]), np.exp(y[m]), 'o', ms=2.2, color=c, alpha=0.75, label=f'{a}–{b}')
b = np.polyfit(x, y, 1); g = np.linspace(x.min(), x.max(), 50); axs[0].plot(np.exp(g), np.exp(np.polyval(b, g)), 'k-', lw=1)
axs[0].set_xscale('log'); axs[0].set_yscale('log'); import matplotlib.ticker as mt
for a, t in [(axs[0].xaxis, [0.05, 0.1, 0.2, 0.4, 0.8]), (axs[0].yaxis, [0.05, 0.1, 0.2, 0.4, 0.8])]:
    a.set_major_locator(mt.FixedLocator(t)); a.set_major_formatter(mt.FixedFormatter([str(v) for v in t])); a.set_minor_formatter(mt.NullFormatter())
axs[0].set_xlabel(r'market volatility $\sigma_m$ (annualized)')
axs[0].set_ylabel(r'quarter effect: geometric mean of $1-\rho_{ij}$'); axs[0].legend(frameon=False, fontsize=6.5, markerscale=2)
axs[0].set_title('12 industries, 401 quarters', fontsize=8)
v = E22['shape']['49']; lo, hi = np.array(v['dist_low']), np.array(v['dist_high'])
axs[1].plot(lo, hi, 'o', ms=1.6, color='#1f4e79', alpha=0.5)
r = np.exp(np.mean(np.log(hi / lo))); g = np.linspace(lo.min(), lo.max(), 10); axs[1].plot(g, r * g, 'k-', lw=1, label=f'common factor on $1-\\rho$: {r:.2f} (distance {np.sqrt(r):.2f})'); axs[1].plot(g, g, ':', color='gray', lw=0.8, label='no change')
axs[1].set_xlabel(r'mean $1-\rho_{ij}$, low-volatility tercile'); axs[1].set_ylabel(r'mean $1-\rho_{ij}$, high-volatility tercile'); axs[1].legend(frameon=False, fontsize=6.5)
axs[1].set_title('49 industries (36 complete), 630 pairs', fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_contraction.pdf')); print('ok')
