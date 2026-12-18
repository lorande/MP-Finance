import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=json.load(open('results2.json')); Bd=json.load(open('bands.json')); Bdm=json.load(open('bands_dm.json'))
C1,C2,C3='#257de0','#f47230','#00b894'; TX='#191919'; GR='#666666'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':GR,'axes.labelcolor':TX,'xtick.color':GR,'ytick.color':GR,'lines.linewidth':2})
T=R['T1']['2000-26']; k=np.arange(1,21); f=np.array(T['f']); g=np.array(T['g'])
fig,ax=plt.subplots(figsize=(5.2,3.6)); ax.axhline(0,color=GR,lw=0.8)
ax.fill_between(k,T['f_lo'],T['f_hi'],color=C1,alpha=0.15,lw=0); ax.fill_between(k,T['g_lo'],T['g_hi'],color=C2,alpha=0.15,lw=0)
ax.plot(k,f,'-o',ms=4,color=C1,label=r'$f(k)=\mathrm{corr}(r_t,|r_{t+k}|)$')
ax.plot(k,g,'-o',ms=4,color=C2,label=r'$g(k)=\mathrm{corr}(|r_t|,r_{t+k})$')
ax.plot(k,-f,'--',lw=1.2,color=C1,alpha=0.7,label=r'reversible prediction for $g$: $-f(k)$')
ax.set_xlabel('lag k (trading days)'); ax.set_ylabel('correlation'); ax.set_xticks([1,5,10,15,20]); ax.legend(frameon=False,fontsize=7.5,loc='lower left',bbox_to_anchor=(0,1.0))
fig.tight_layout(); fig.savefig('fig1_casimir.pdf'); fig.savefig('fig1_casimir.png',dpi=130)
d=R['T2_dec']; labs=list(d.keys()); x=np.arange(len(labs))
fig,axs=plt.subplots(1,2,figsize=(6.6,2.7))
axs[0].plot(x,[d[l]['ratio'] for l in labs],'-o',ms=4,color=C1); axs[0].axhline(1,color=GR,lw=0.8,ls='--'); axs[0].set_ylabel('RMS asymmetry / sampling noise')
axs[1].plot(x,[100*d[l]['frac_sig'] for l in labs],'-o',ms=4,color=C1); axs[1].axhline(5,color=GR,lw=0.8,ls='--'); axs[1].set_ylabel('% pairs with significant asymmetry')
axs[0].text(len(x)-1,1.08,'reciprocity',fontsize=7,color=GR,ha='right'); axs[1].text(len(x)-1,6.5,'5% (null)',fontsize=7,color=GR,ha='right')
for a in axs: a.set_xticks(x); a.set_xticklabels(labs,rotation=45,fontsize=7.5); a.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig('fig2_reciprocity.pdf'); fig.savefig('fig2_reciprocity.png',dpi=130)
t=np.arange(1,61)
fig,ax=plt.subplots(figsize=(5.2,3.0))
for key,c,lab in [('rho',GR,r'spontaneous: autocorrelation of $|r|$'),('Rn',C2,r'after large negative returns (top 10% $|r|$)'),('Rp',C1,r'after large positive returns (top 10% $|r|$)')]:
    ax.fill_between(t,Bd[key]['lo'],Bd[key]['hi'],color=c,alpha=0.13,lw=0); ax.plot(t,Bd[key]['est'],color=c,label=lab,lw=2.5 if key=='rho' else 2)
ax.set_xlabel(r'$\tau$ (trading days)'); ax.set_ylabel('normalized relaxation'); ax.legend(frameon=False,fontsize=7.5)
fig.tight_layout(); fig.savefig('fig3_regression.pdf'); fig.savefig('fig3_regression.png',dpi=130)
fig,axs=plt.subplots(1,2,figsize=(6.8,2.9),sharey=True)
for a,(F,Bk,lf,lb) in zip(axs,[('Fn','Bp','after large negative returns','before large positive returns'),('Fp','Bn','after large positive returns','before large negative returns')]):
    for key,c,lab in [(F,C2,lf),(Bk,C1,lb)]:
        a.fill_between(t,Bdm[key]['lo'],Bdm[key]['hi'],color=c,alpha=0.13,lw=0); a.plot(t,Bdm[key]['est'],color=c,label=lab)
    a.axhline(0,color=GR,lw=0.8); a.set_xlabel(r'$\tau$ (trading days)'); a.legend(frameon=False,fontsize=7.5)
axs[0].set_ylabel(r'excess $|r|$ (units of mean $|r|$)')
fig.tight_layout(); fig.savefig('fig4_conditional.pdf'); fig.savefig('fig4_conditional.png',dpi=130)
