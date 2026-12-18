import numpy as np, json
from load import ff, ind
import tests_util; tests_util.rng=np.random.default_rng(303)
from tests_util import sboot, ci, PER
L=lambda x: 100*np.log1p(x/100)
m=L(ff()); I=L(ind()); fixed=json.load(open('results2.json'))['fixed36']
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return float((a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean()))
O={}
# (a) drift: demeaned returns
def S5(r):
    v=np.abs(r); return sum(corr(r[:-k],v[k:])+corr(v[:-k],r[k:]) for k in range(1,6))
O['S5_demeaned']={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; x=r-r.mean(); n=len(x)
    O['S5_demeaned'][nm]=dict(mean_r=float(r.mean()),est=S5(x),ci=ci([S5(x[sboot(n)]) for _ in range(300)]))
print('demeaned',O['S5_demeaned'])
# (b) decomposition of S5 by magnitude class of the odd return
EDG=[0,50,75,90,99,100]
def decomp(x):
    v=np.abs(x); xc=x-x.mean(); vc=v-v.mean(); s=np.sqrt((xc**2).mean()*(vc**2).mean())
    q=np.percentile(v,EDG); q[-1]=np.inf
    out=[]
    for j in range(len(EDG)-1):
        ind_=(v>=q[j])&(v<q[j+1])
        c=0.0
        for k in range(1,6):
            c+=(xc[:-k]*ind_[:-k]*vc[k:]).mean()+(vc[:-k]*xc[k:]*ind_[k:]).mean()
        out.append(c/s)
    return np.array(out)
O['decomp']={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; n=len(r); e=decomp(r); B=np.array([decomp(r[sboot(n)]) for _ in range(400)])
    xd=r-r.mean(); ed=decomp(xd)
    O['decomp'][nm]={f'{EDG[j]}-{EDG[j+1]}':dict(est=float(e[j]),ci=ci(B[:,j]),est_demeaned=float(ed[j])) for j in range(len(e))}
    O['decomp'][nm]['total']=dict(est=float(e.sum()),ci=ci(B.sum(1)))
    O['decomp'][nm]['below90']=dict(est=float(e[:3].sum()),ci=ci(B[:,:3].sum(1)))
    O['decomp'][nm]['top10']=dict(est=float(e[3:].sum()),ci=ci(B[:,3:].sum(1)))
    print('decomp',nm,{k:(round(v['est'],3),[round(c,3) for c in v['ci']]) for k,v in O['decomp'][nm].items()})
# (c) joint test of full profiles in eq. (2), raw and demeaned
K=60
def prof(r):
    v=np.abs(r); mu=v.mean(); q=np.percentile(v,90); n=len(r); idx=np.arange(K,n-K); big=v[idx]>=q
    neg=idx[big&(r[idx]<0)]; pos=idx[big&(r[idx]>0)]
    fw=lambda J: np.array([(v[J+k]-mu).mean() for k in range(1,K+1)])/mu
    bw=lambda J: np.array([(v[J-k]-mu).mean() for k in range(1,K+1)])/mu
    return np.concatenate([fw(neg)-bw(pos), fw(pos)-bw(neg)])
O['profile_joint']={}
for nm,(a,b) in PER.items():
    for lab,r in [('raw',m.loc[a:b].values),('demeaned',m.loc[a:b].values-m.loc[a:b].values.mean())]:
        n=len(r); d=prof(r); B=np.array([prof(r[sboot(n,250)]) for _ in range(400)]); se=B.std(0)
        res={}
        for part,sl in [('Fneg=Bpos',slice(0,K)),('Fpos=Bneg',slice(K,2*K)),('both',slice(0,2*K))]:
            Q=((d[sl]/se[sl])**2).sum(); Qb=(((B[:,sl]-d[sl])/se[sl])**2).sum(1)
            M=np.abs(d[sl]/se[sl]).max(); Mb=np.abs((B[:,sl]-d[sl])/se[sl]).max(1)
            res[part]=dict(p_Q=float((Qb>=Q).mean()),p_max=float((Mb>=M).mean()),integral=float(d[sl].sum()))
        O['profile_joint'][f'{nm}|{lab}']=res; print('profile',nm,lab,res)
# (d) aggregation: absolute and noise-corrected asymmetry, all start offsets
def lagA(X):
    X=X-X.mean(0); n=len(X); C0=X.T@X/n; C1=X[:-1].T@X[1:]/(n-1); d=np.sqrt(np.diag(C0)); R1=C1/np.outer(d,d); return (R1-R1.T)/2
def recip(X,nb=120):
    n,k=X.shape; iu=np.triu_indices(k,1); A=lagA(X)[iu]; Bs=np.array([lagA(X[sboot(n)])[iu] for _ in range(nb)]); se=Bs.std(0)
    Q=(A**2/se**2).sum(); Qb=(((Bs-A)**2)/se**2).sum(1)
    rms=np.sqrt((A**2).mean()); noise=np.sqrt((se**2).mean())
    return dict(rms=float(rms),noise=float(noise),corrected=float(np.sqrt(max(rms**2-noise**2,0))),joint_p=float((Qb>=Q).mean()))
O['agg']={}
for nm,(a,b) in PER.items():
    X=I.loc[a:b,fixed].dropna().values
    for h in [1,2,5,10]:
        rows=[]
        for s0 in range(h):
            Y=X[s0:]; nn=len(Y)//h; Y=Y[:nn*h].reshape(nn,h,-1).sum(1); rows.append(recip(Y))
        O['agg'][f'{nm}|h={h}']=dict(rms=float(np.mean([r['rms'] for r in rows])),noise=float(np.mean([r['noise'] for r in rows])),
            corrected=float(np.mean([r['corrected'] for r in rows])),corrected_range=[float(min(r['corrected'] for r in rows)),float(max(r['corrected'] for r in rows))],
            joint_p_median=float(np.median([r['joint_p'] for r in rows])),joint_p_range=[float(min(r['joint_p'] for r in rows)),float(max(r['joint_p'] for r in rows))],n=int(len(X)//h))
        print('agg',nm,h,{k:(round(v,4) if isinstance(v,float) else v) for k,v in O['agg'][f'{nm}|h={h}'].items()})
json.dump(O,open('results3.json','w'),indent=1)
