import numpy as np, json
from load import ff
import tests_util; tests_util.rng=np.random.default_rng(505)
from tests_util import sboot, ci, PER
m=100*np.log1p(ff()/100); O={}
R3=json.load(open('results3.json'))
# 1. Holm on full-profile tests (demeaned = primary; also raw)
def holm(ps):
    ps=np.array(ps); o=np.argsort(ps); n=len(ps); adj=np.empty(n); run=0
    for r,i in enumerate(o): run=max(run,(n-r)*ps[i]); adj[i]=min(1,run)
    return adj.tolist()
O['holm']={}
for lab in ['demeaned','raw']:
    for stat in ['p_Q','p_max']:
        keys=[(p,rel) for rel in ['Fneg=Bpos','Fpos=Bneg'] for p in ['1926-62','1963-99','2000-26']]
        ps=[R3['profile_joint'][f'{p}|{lab}'][rel][stat] for p,rel in keys]
        O['holm'][f'{lab}|{stat}']={f'{p}|{rel}':dict(p=pv,holm=h) for (p,rel),pv,h in zip(keys,ps,holm(ps))}
        print(lab,stat,{k:(round(v['p'],3),round(v['holm'],3)) for k,v in O['holm'][f'{lab}|{stat}'].items()})
# 2. share of top 10% in S5 with CI
EDG=[0,50,75,90,99,100]
def decomp(x):
    v=np.abs(x); xc=x-x.mean(); vc=v-v.mean(); s=np.sqrt((xc**2).mean()*(vc**2).mean()); q=np.percentile(v,EDG); q[-1]=np.inf; out=[]
    for j in range(5):
        b=(v>=q[j])&(v<q[j+1]); out.append(sum((xc[:-k]*b[:-k]*vc[k:]).mean()+(vc[:-k]*xc[k:]*b[k:]).mean() for k in range(1,6))/s)
    return np.array(out)
O['share']={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; n=len(r); e=decomp(r); B=np.array([decomp(r[sboot(n)]) for _ in range(400)])
    sh=B[:,3:].sum(1)/B.sum(1)
    O['share'][nm]=dict(est=float(e[3:].sum()/e.sum()),ci=ci(sh))
    print('share',nm,round(O['share'][nm]['est'],2),[round(c,2) for c in O['share'][nm]['ci']])
# 3. block-size sensitivity of relaxation tests
K=60
def acf(v,K): v=v-v.mean(); s=(v*v).mean(); return np.array([(v[:-k]*v[k:]).mean()/s for k in range(1,K+1)])
def resp(v,mask,K):
    mu=v.mean(); idx=np.where(mask[:-K])[0]; den=(v[idx]-mu).mean(); return np.array([(v[idx+k]-mu).mean()/den for k in range(1,K+1)])
def st(r):
    v=np.abs(r); rho=acf(v,K).sum(); q=np.percentile(v,[90,99])
    rn=resp(v,(v>=q[0])&(r<0),K).sum()/rho; rp=resp(v,(v>=q[0])&(r>0),K).sum()/rho
    return [rn,rp,rn-rp,resp(v,v>=q[1],K).sum()/rho]
O['blocks']={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; n=len(r); e=st(r); O['blocks'][nm]={'est':e}
    for L in [60,125,250,500]:
        B=np.array([st(r[sboot(n,L)]) for _ in range(250)])
        O['blocks'][nm][L]=[ci(B[:,j]) for j in range(4)]
        print('blk',nm,L,[(round(x,2),[round(c,2) for c in ci(B[:,j])]) for j,x in enumerate(e)])
json.dump(O,open('results4.json','w'),indent=1)
