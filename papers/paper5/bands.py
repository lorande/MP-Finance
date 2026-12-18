import numpy as np, json
from load import ff
import tests_util; tests_util.rng=np.random.default_rng(77)
from tests_util import sboot
m=100*np.log1p(ff()/100); r0=m.loc["2000":"2026"].values; n=len(r0); K=60
def curves(r):
    v=np.abs(r); mu=v.mean(); q=np.percentile(v,90)
    vc=v-mu; s=(vc*vc).mean(); rho=np.array([(vc[:-k]*vc[k:]).mean()/s for k in range(1,K+1)])
    idx=np.arange(K,n-K); big=v[idx]>=q; neg=idx[big&(r[idx]<0)]; pos=idx[big&(r[idx]>0)]
    fw=lambda J: np.array([vc[J+k].mean() for k in range(1,K+1)]); bw=lambda J: np.array([vc[J-k].mean() for k in range(1,K+1)])
    Rn=fw(neg)/vc[neg].mean(); Rp=fw(pos)/vc[pos].mean()
    return dict(rho=rho,Rn=Rn,Rp=Rp,Fn=fw(neg)/mu,Bp=bw(pos)/mu,Fp=fw(pos)/mu,Bn=bw(neg)/mu)
# bands.json: raw returns (fig. 2); bands_dm.json: demeaned returns (fig. 4). Same seed for each, as in the paper.
for r,fn in [(r0,'bands.json'),(r0-r0.mean(),'bands_dm.json')]:
    tests_util.rng=np.random.default_rng(77)
    est=curves(r); B=[curves(r[sboot(n,250)]) for _ in range(300)]
    out={k:dict(est=est[k].tolist(),lo=np.percentile([b[k] for b in B],2.5,0).tolist(),hi=np.percentile([b[k] for b in B],97.5,0).tolist()) for k in est}
    json.dump(out,open(fn,'w'))
