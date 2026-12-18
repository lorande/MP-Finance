"""Helpers for Paper 5: ind_ew() loads equal-weighted industry returns (used by final2.py).
The __main__ block holds exploratory robustness checks that are not reported in the paper."""
import numpy as np, pandas as pd, json, io
from load import ff, ind, vix, read
import tests_util; tests_util.rng=np.random.default_rng(21)
from tests_util import sboot, ci, PER
def ind_ew(n=49):
    t=read(f'{n}_Industry_Portfolios_Daily.csv').split('\n')
    a=[k for k,l in enumerate(t) if 'Average Equal Weighted Returns -- Daily' in l][0]; h=a+1; rows=[]
    for l in t[h+1:]:
        if not l[:8].strip().isdigit(): break
        rows.append(l)
    df=pd.read_csv(io.StringIO('\n'.join([t[h]]+rows)),index_col=0); df.index=pd.to_datetime(df.index.astype(str)); df.columns=[c.strip() for c in df.columns]
    return df.where(df>-99)
if __name__=='__main__':
    L=lambda x: 100*np.log1p(x/100)
    m=L(ff()); I=L(ind()); E=L(ind_ew()); V=vix()
    def corr(a,b): a=a-a.mean(); b=b-b.mean(); return float((a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean()))
    O={}
    # 1. log returns: S5 and period differences
    def S(r,K=5):
        v=np.abs(r); return sum(corr(r[:-k],v[k:])+corr(v[:-k],r[k:]) for k in range(1,K+1))
    bs={}; O['S5_log']={}
    for nm,(a,b) in PER.items():
        r=m.loc[a:b].values; n=len(r); bs[nm]=np.array([S(r[sboot(n)]) for _ in range(400)])
        O['S5_log'][nm]=dict(est=S(r),ci=ci(bs[nm]))
    for x,y in [('2000-26','1926-62'),('2000-26','1963-99'),('1963-99','1926-62')]:
        d=bs[x]-bs[y]; O['S5_log'][f'{x} minus {y}']=dict(est=O['S5_log'][x]['est']-O['S5_log'][y]['est'],ci=ci(d),p_one_sided=float((d>=0).mean()))
    print('S5',json.dumps(O['S5_log']))
    # 2. reversibility of sign-conditioned relaxation
    K=60
    def prof(r):
        v=np.abs(r); mu=v.mean(); q=np.percentile(v,90); n=len(r)
        idx=np.arange(K,n-K); big=v[idx]>=q
        neg=idx[big&(r[idx]<0)]; pos=idx[big&(r[idx]>0)]
        fw=lambda I_: np.array([(v[I_+k]-mu).mean() for k in range(1,K+1)])/mu
        bw=lambda I_: np.array([(v[I_-k]-mu).mean() for k in range(1,K+1)])/mu
        return fw(neg),bw(pos),fw(pos),bw(neg)
    O['cond_rev']={}; curves={}
    for nm,(a,b) in list(PER.items()):
        r=m.loc[a:b].values; n=len(r)
        Fn,Bp,Fp,Bn=prof(r)
        st=lambda Fn,Bp,Fp,Bn: [ (Fn-Bp).sum(), (Fp-Bn).sum(), (Fn-Bn).sum(), (Fp-Bp).sum(), Fn.sum(),Bp.sum(),Fp.sum(),Bn.sum()]
        e=st(Fn,Bp,Fp,Bn); B=np.array([st(*prof(r[sboot(n,250)])) for _ in range(300)])
        names=['F-minus_B+','F+minus_B-','F-minus_B-','F+minus_B+','F-','B+','F+','B-']
        O['cond_rev'][nm]={k:dict(est=float(e[j]),ci=ci(B[:,j])) for j,k in enumerate(names)}
        if nm=='2000-26': curves=dict(Fn=Fn.tolist(),Bp=Bp.tolist(),Fp=Fp.tolist(),Bn=Bn.tolist())
        print('cond',nm,{k:(round(v['est'],2),[round(c,2) for c in v['ci']]) for k,v in O['cond_rev'][nm].items()})
    O['cond_curves']=curves
    # 3-5. reciprocity: fixed 36 industries, aggregation, EW; joint test
    fixed=I.loc['1926':'1962'].dropna(axis=1).columns.tolist(); O['fixed36']=fixed
    def lagA(X):
        X=X-X.mean(0); n=len(X); C0=X.T@X/n; C1=X[:-1].T@X[1:]/(n-1); d=np.sqrt(np.diag(C0)); R1=C1/np.outer(d,d); return (R1-R1.T)/2
    def recip(X,nb=150):
        n,k=X.shape; iu=np.triu_indices(k,1); A=lagA(X)[iu]
        Bs=np.array([lagA(X[sboot(n)])[iu] for _ in range(nb)]); se=Bs.std(0)
        Q=(A**2/se**2).sum(); Qb=(((Bs-A)**2)/se**2).sum(1)    # centered bootstrap for joint test
        return dict(n=n,k=k,ratio=float(np.sqrt((A**2).mean())/np.sqrt((se**2).mean())),frac_sig=float((np.abs(A/se)>1.96).mean()),joint_p=float((Qb>=Q).mean()))
    def agg(df,h):
        g=np.arange(len(df))//h; return df.groupby(g).sum().iloc[:-1] if h>1 else df
    O['recip']={}
    for nm,(a,b) in PER.items():
        for lab,src in [('VW',I),('EW',E)]:
            X=src.loc[a:b,fixed].dropna()
            for h in [1,2,5,10]:
                if lab=='EW' and h>1: continue
                res=recip(agg(X,h).values); O['recip'][f'{nm}|{lab}|h={h}']=res; print('recip',nm,lab,h,res)
    dec={}
    for y in range(1930,2030,10):
        X=I.loc[str(y):str(min(y+9,2026)),fixed].dropna(); dec[f'{y}s']=recip(X.values,120); print('dec36',y,dec[f'{y}s'])
    O['recip_dec36']=dec
    # 6-7. regression ratios at horizons; VIX^2
    def acf(v,K): v=v-v.mean(); s=(v*v).mean(); return np.array([(v[:-k]*v[k:]).mean()/s for k in range(1,K+1)])
    def resp(v,mask,K):
        mu=v.mean(); idx=np.where(mask[:-K])[0]; den=(v[idx]-mu).mean(); return np.array([(v[idx+k]-mu).mean()/den for k in range(1,K+1)])
    O['horizons']={}
    for nm,(a,b) in PER.items():
        r=m.loc[a:b].values; v=np.abs(r); q=np.percentile(v,[90,99]); row={}
        for K_ in [20,40,60,120]:
            rho=acf(v,K_).sum(); row[K_]=dict(top1=float(resp(v,v>=q[1],K_).sum()/rho),neg=float(resp(v,(v>=q[0])&(r<0),K_).sum()/rho),pos=float(resp(v,(v>=q[0])&(r>0),K_).sum()/rho))
        O['horizons'][nm]=row; print('hor',nm,json.dumps(row))
    for lab,vv in [('VIX',V.loc['1990':'2026'].values),('VIX2',V.loc['1990':'2026'].values**2)]:
        q=np.percentile(vv,[25,75,90,99]); rho=acf(vv,60).sum()
        res={c:float(resp(vv,mk,60).sum()/rho) for c,mk in [('calm',vv<=q[0]),('75-90',(vv>=q[1])&(vv<q[2])),('90-99',(vv>=q[2])&(vv<q[3])),('99+',vv>=q[3])]}
        O[lab]=res; print(lab,res)
    json.dump(O,open('robust.json','w'),indent=1)
    
