import numpy as np, json
from load import ff
import tests_util; tests_util.rng=np.random.default_rng(606)
from tests_util import sboot, ci, PER
m=100*np.log1p(ff()/100); K=60
def acf(v): v=v-v.mean(); s=(v*v).mean(); return np.array([(v[:-k]*v[k:]).mean()/s for k in range(1,K+1)])
def resp(v,mask):
    mu=v.mean(); idx=np.where(mask[:-K])[0]; den=(v[idx]-mu).mean(); return np.array([(v[idx+k]-mu).mean()/den for k in range(1,K+1)])
def stats(r):
    v=np.abs(r); mu=v.mean(); q90=np.percentile(v,90); rho=acf(v).sum()
    top=v>=q90; diff=(resp(v,top&(r<0)).sum()-resp(v,top&(r>0)).sum())/rho
    # magnitude-matched: 5 quantile bins of |r| within the top 10%
    idx=np.where(top[:-K])[0]; e=np.percentile(v[idx],[0,20,40,60,80,100]); e[-1]=np.inf
    fut=np.array([v[idx+k] for k in range(1,K+1)]).sum(0)/mu - K   # sum over tau of (v-mu)/mu
    dn=[];mn=[];mp=[]
    for j in range(5):
        b=(v[idx]>=e[j])&(v[idx]<e[j+1]); n_=b&(r[idx]<0); p_=b&(r[idx]>0)
        if n_.sum()<5 or p_.sum()<5: continue
        mn.append(fut[n_].mean()); mp.append(fut[p_].mean())
    mn=np.array(mn); mp=np.array(mp)
    # magnitude gap within top 10% (mean |r| neg vs pos)
    gap=v[idx][r[idx]<0].mean()/v[idx][r[idx]>0].mean()
    return [diff, (mn-mp).mean(), mn.mean(), mp.mean(), gap]
def holm(ps):
    ps=np.array(ps); o=np.argsort(ps); n=len(ps); adj=np.empty(n); run=0
    for r_,i in enumerate(o): run=max(run,(n-r_)*ps[i]); adj[i]=min(1,run)
    return adj.tolist()
O={}; p1=[];p2=[]
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; n=len(r); e=stats(r); B=np.array([stats(r[sboot(n,250)]) for _ in range(400)])
    pv=lambda x: float(min(1,2*min((x<=0).mean(),(x>=0).mean())))
    O[nm]=dict(diff=e[0],diff_ci=ci(B[:,0]),diff_p=pv(B[:,0]),matched=e[1],matched_ci=ci(B[:,1]),matched_p=pv(B[:,1]),
               neg_mean=e[2],pos_mean=e[3],rel=e[1]/e[3],gap=e[4])
    p1.append(O[nm]['diff_p']); p2.append(O[nm]['matched_p'])
for nm,h1,h2 in zip(PER,holm(p1),holm(p2)): O[nm]['diff_holm']=h1; O[nm]['matched_holm']=h2
for nm in PER: print(nm,{k:(round(v,3) if isinstance(v,float) else [round(c,2) for c in v]) for k,v in O[nm].items()})
json.dump(O,open('results5.json','w'),indent=1)
