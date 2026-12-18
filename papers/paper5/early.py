import numpy as np, json
from load import ff
import tests_util; tests_util.rng=np.random.default_rng(404)
from tests_util import sboot, ci, PER
m=100*np.log1p(ff()/100); K=60
def prof(r):
    v=np.abs(r); mu=v.mean(); q=np.percentile(v,90); n=len(r); idx=np.arange(K,n-K); big=v[idx]>=q
    neg=idx[big&(r[idx]<0)]; pos=idx[big&(r[idx]>0)]
    fw=lambda J: np.array([(v[J+k]-mu).mean() for k in range(1,K+1)])/mu
    bw=lambda J: np.array([(v[J-k]-mu).mean() for k in range(1,K+1)])/mu
    d=fw(neg)-bw(pos); e=fw(pos)-bw(neg); return [d[:10].sum(),d[10:].sum(),e[:10].sum(),e[10:].sum()]
O={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; x=r-r.mean(); n=len(x); est=prof(x); B=np.array([prof(x[sboot(n,250)]) for _ in range(400)])
    O[nm]={k:dict(est=float(est[j]),ci=ci(B[:,j])) for j,k in enumerate(['Fneg-Bpos_1-10','Fneg-Bpos_11-60','Fpos-Bneg_1-10','Fpos-Bneg_11-60'])}
    print(nm,{k:(round(v['est'],2),[round(c,2) for c in v['ci']]) for k,v in O[nm].items()})
json.dump(O,open('results3_early.json','w'),indent=1)
