"""Figures for Paper 1 (bridge kernel). Recomputes yearly out-of-sample correlations from the frozen data."""
import os, sys, datetime as dt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from relfin import data, clock, policy, results
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
cols = {'DI': '#1f4e79', 'UST': '#b03a2e', 'Canada': '#7d6608', 'Chile': '#196f3d', 'UK': '#6c3483'}
fig, ax = plt.subplots(figsize=(5.2, 3.4)); bins = np.linspace(0, 2.4, 13)
for n in cols:
    c = data.load(n).weekly(); y0 = data.MARKETS[n]['start']; X, Cv = [], []
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y)
        if len(cy.Z) < 30: continue
        tc = policy.tau_c(c.policy, dt.date(Y - 1, 12, 31)); D = clock.zeta_dist(c.T, tc); C = np.corrcoef(cy.changes().T)
        iu = np.triu_indices(len(c.T), 1); X += list(D[iu]); Cv += list(C[iu])
    X, Cv = np.array(X), np.array(Cv); mid, med, lo, hi = [], [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (X >= a) & (X < b)
        if m.sum() >= 8: mid.append((a + b) / 2); med.append(np.median(Cv[m])); lo.append(np.percentile(Cv[m], 25)); hi.append(np.percentile(Cv[m], 75))
    mid = np.array(mid); ax.errorbar(mid + (list(cols).index(n) - 2) * 0.02, med, yerr=[np.array(med) - lo, np.array(hi) - med], fmt='o', ms=3, lw=0.8, color=cols[n], label=n)
x = np.linspace(0, 2.4, 200); ax.plot(x, np.cosh(x) ** -0.5, 'k-', lw=1.4, label=r'$\mathrm{sech}^{1/2}(\Delta\zeta)$')
ax.set_xlabel(r'$|\zeta_i-\zeta_j|$,  $\zeta=\frac{1}{2}\ln(A/A_{\rm ref})$, $\tau_c$ from the 12 prior years of policy decisions')
ax.set_ylabel('correlation of weekly changes\n(out-of-sample year)'); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_kernel.pdf')); plt.close(fig)
# Figure 2: yearly OOS RMSE, bridge vs string vs ln T
R = results.get('e02_bridge_oos'); S = results.get('e09_string_comparison')
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
for ax, n in zip(axs, ['DI', 'UST', 'Canada', 'Chile']):
    yrs = sorted(int(y) for y in R[n]['by_year']); b = [R[n]['by_year'][str(y)]['sech_half'] for y in yrs]; l = [R[n]['by_year'][str(y)]['lnT_calibrated'] for y in yrs]
    s = [S[n]['by_year'][str(y)]['string'] if str(y) in S[n]['by_year'] else np.nan for y in yrs]
    ax.plot(yrs, b, 'k-o', ms=2.5, lw=1, label=r'sech$^{1/2}$ (0 par.)'); ax.plot(yrs, s, '-s', color='#b03a2e', ms=2.5, lw=0.8, label='string (2 par.)'); ax.plot(yrs, l, '-^', color='#7f8c8d', ms=2.5, lw=0.8, label=r'$\ln T$ kernel (1 par.)')
    ax.set_title(n, fontsize=9); ax.tick_params(labelsize=7)
axs[0].set_ylabel('RMSE of correlations'); axs[0].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_oos.pdf')); plt.close(fig); print('figures written')
