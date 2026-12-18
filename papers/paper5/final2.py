import numpy as np, pandas as pd, json
from load import ff, ind, vix
from rob import ind_ew   # reuse loader (rob.py guarded below)
import tests_util; tests_util.rng=np.random.default_rng(2026)
from tests_util import sboot, ci, PER
L=lambda x: 100*np.log1p(x/100)
m=L(ff()); I=L(ind()); E=L(ind_ew()); V=vix().loc['1990':'2026']
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return float((a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean()))
R={}
# ---------- T1
def fg(r,K):
    v=np.abs(r); return np.array([corr(r[:-k],v[k:]) for k in range(1,K+1)]), np.array([corr(v[:-k],r[k:]) for k in range(1,K+1)])
def zumbach(r):
    n=len(r); r2=r**2; c=np.convolve(r,np.ones(5),'valid'); t=np.arange(24,n-21)
    fp=np.sqrt(np.array([r2[s-19:s+1].mean() for s in t])); fu=np.sqrt(np.array([r2[s+1:s+21].mean() for s in t]))
    cp=np.sqrt(np.array([np.mean(c[[s-19,s-14,s-9,s-4]]**2) for s in t])/5); cf=np.sqrt(np.array([np.mean(c[[s+1,s+6,s+11,s+16]]**2) for s in t])/5)
    return corr(cp,fu)-corr(fp,cf)
T1={}; S5b={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; n=len(r); f,g=fg(r,20)
    B=[fg(r[sboot(n)],20) for _ in range(400)]; Bf=np.array([x[0] for x in B]); Bg=np.array([x[1] for x in B])
    S5b[nm]=(Bf[:,:5]+Bg[:,:5]).sum(1)
    bz=[zumbach(r[sboot(n)]) for _ in range(150)]
    T1[nm]=dict(n=n,f1=f[0],g1=g[0],S1=f[0]+g[0],S1_ci=ci(Bf[:,0]+Bg[:,0]),f5=f[:5].sum(),f5_ci=ci(Bf[:,:5].sum(1)),g5=g[:5].sum(),g5_ci=ci(Bg[:,:5].sum(1)),
                S5=(f[:5]+g[:5]).sum(),S5_ci=ci(S5b[nm]),S20=(f+g).sum(),S20_ci=ci((Bf+Bg).sum(1)),zumbach=zumbach(r),zumbach_ci=ci(bz),
                f=f.tolist(),g=g.tolist(),f_lo=np.percentile(Bf,2.5,0).tolist(),f_hi=np.percentile(Bf,97.5,0).tolist(),g_lo=np.percentile(Bg,2.5,0).tolist(),g_hi=np.percentile(Bg,97.5,0).tolist())
    T1[nm]={k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in T1[nm].items()}
    print('T1',nm,{k:T1[nm][k] for k in ['S1','S1_ci','S5','S5_ci','g5','g5_ci','S20','S20_ci','zumbach','zumbach_ci']})
T1['diff']={}
for x,y in [('2000-26','1926-62'),('2000-26','1963-99'),('1963-99','1926-62')]:
    d=S5b[x]-S5b[y]; T1['diff'][f'{x}|{y}']=dict(est=T1[x]['S5']-T1[y]['S5'],ci=ci(d),p2=float(2*min((d>=0).mean(),(d<=0).mean())))
print(T1['diff']); R['T1']=T1
# ---------- T4 conditional reversibility
K=60
def prof(r):
    v=np.abs(r); mu=v.mean(); q=np.percentile(v,90); n=len(r); idx=np.arange(K,n-K); big=v[idx]>=q
    neg=idx[big&(r[idx]<0)]; pos=idx[big&(r[idx]>0)]
    fw=lambda J: np.array([(v[J+k]-mu).mean() for k in range(1,K+1)])/mu
    bw=lambda J: np.array([(v[J-k]-mu).mean() for k in range(1,K+1)])/mu
    return fw(neg),bw(pos),fw(pos),bw(neg),len(neg),len(pos)
T4={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; n=len(r); Fn,Bp,Fp,Bn,nn,npos=prof(r)
    st=lambda P: [(P[0]-P[1]).sum(),(P[2]-P[3]).sum(),(P[0]-P[3]).sum(),(P[2]-P[1]).sum(),P[0].sum(),P[1].sum(),P[2].sum(),P[3].sum()]
    BB=[prof(r[sboot(n,250)]) for _ in range(300)]; B=np.array([st(P) for P in BB])
    names=['Fneg_minus_Bpos','Fpos_minus_Bneg','Fneg_minus_Bneg','Fpos_minus_Bpos','Fneg','Bpos','Fpos','Bneg']
    T4[nm]={k:dict(est=float(e),ci=ci(B[:,j])) for j,(k,e) in enumerate(zip(names,st((Fn,Bp,Fp,Bn))))}
    T4[nm]['n_events']=[nn,npos]
    if nm=='2000-26':
        D1=np.array([P[0]-P[1] for P in BB])
        T4['curves']=dict(Fn=Fn.tolist(),Bp=Bp.tolist(),Fp=Fp.tolist(),Bn=Bn.tolist(),d_lo=np.percentile(D1,2.5,0).tolist(),d_hi=np.percentile(D1,97.5,0).tolist())
    print('T4',nm,{k:(round(v['est'],2),[round(c,2) for c in v['ci']]) for k,v in T4[nm].items() if k!='n_events'},T4[nm]['n_events'])
R['T4']=T4
# ---------- T2 reciprocity, fixed 36 industries
fixed=I.loc['1926':'1962'].dropna(axis=1).columns.tolist(); R['fixed36']=fixed
def lagst(X):
    X=X-X.mean(0); n=len(X); C0=X.T@X/n; C1=X[:-1].T@X[1:]/(n-1); d=np.sqrt(np.diag(C0)); R1=C1/np.outer(d,d)
    dC=np.diag(C0)-np.diag(C1); chi=(C1-C1.T)/(2*np.sqrt(np.outer(dC,dC))); return R1,(R1-R1.T)/2,chi
def recip(X,nb=200,full=True):
    n,k=X.shape; iu=np.triu_indices(k,1); R1,A,chi=lagst(X); a=A[iu]
    Bs=np.array([lagst(X[sboot(n)])[1][iu] for _ in range(nb)]); se=Bs.std(0)
    Q=(a**2/se**2).sum(); Qb=(((Bs-a)**2)/se**2).sum(1)
    out=dict(n=n,k=k,rms_asym=float(np.sqrt((a**2).mean())),noise=float(np.sqrt((se**2).mean())),frac_sig=float((np.abs(a/se)>1.96).mean()),joint_p=float((Qb>=Q).mean()))
    out['ratio']=out['rms_asym']/out['noise']
    if full:
        out.update(rms_sym=float(np.sqrt((((R1+R1.T)/2)[iu]**2).mean())),chi_med=float(np.median(np.abs(chi[iu]))),chi_p90=float(np.percentile(np.abs(chi[iu]),90)),
                   own_ac1=float(np.diag(R1).mean()),corr_lead_ownac=corr(A.sum(1),np.diag(R1)))
    return out
def agg(df,h):
    g=np.arange(len(df))//h; return df.groupby(g).sum().iloc[:-1] if h>1 else df
T2={}
for nm,(a,b) in PER.items():
    X=I.loc[a:b,fixed].dropna(); T2[nm]=recip(X.values); print('T2',nm,T2[nm])
    for h in [2,5,10]: T2[f'{nm}|h={h}']=recip(agg(X,h).values,full=False); print('  h',h,T2[f'{nm}|h={h}'])
    T2[f'{nm}|EW']=recip(E.loc[a:b,fixed].dropna().values,full=False); print('  EW',T2[f'{nm}|EW'])
    Xa=I.loc[a:b].dropna(axis=1); T2[f'{nm}|all']=recip(Xa.values,full=False); print('  all',T2[f'{nm}|all'])
dec={}
for y in range(1930,2030,10):
    X=I.loc[str(y):str(min(y+9,2026)),fixed].dropna(); dec[f'{y}s']=recip(X.values,150,False); print('dec',y,{k:round(v,3) for k,v in dec[f'{y}s'].items()})
R['T2']=T2; R['T2_dec']=dec
# ---------- T3 regression
def acf(v,K): v=v-v.mean(); s=(v*v).mean(); return np.array([(v[:-k]*v[k:]).mean()/s for k in range(1,K+1)])
def resp(v,mask,K):
    mu=v.mean(); idx=np.where(mask[:-K])[0]; den=(v[idx]-mu).mean(); return np.array([(v[idx+k]-mu).mean()/den for k in range(1,K+1)])
def t3stats(v,r,K=60):
    rho=acf(v,K); q=np.percentile(v,[25,75,90,99]); o=[resp(v,v<=q[0],K).sum(),resp(v,(v>=q[1])&(v<q[2]),K).sum(),resp(v,(v>=q[2])&(v<q[3]),K).sum(),resp(v,v>=q[3],K).sum()]
    if r is not None: rn=resp(v,(v>=q[2])&(r<0),K).sum(); rp=resp(v,(v>=q[2])&(r>0),K).sum(); o+=[rn,rp,rn-rp]
    return [x/rho.sum() for x in o],rho
def t3(v,r=None,nb=300):
    est,rho=t3stats(v,r); n=len(v)
    B=[]
    for _ in range(nb):
        i=sboot(n,250); B.append(t3stats(v[i],None if r is None else r[i])[0])
    B=np.array(B); names=['calm','75-90','90-99','99+']+(['neg','pos','neg-pos'] if r is not None else [])
    return {k:dict(est=float(e),ci=ci(B[:,j])) for j,(k,e) in enumerate(zip(names,est))}|{'tau_rho':float(rho.sum())},rho
T3={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; T3[nm],rho=t3(np.abs(r),r)
    if nm=='2000-26':
        v=np.abs(r); q=np.percentile(v,[90]); 
        T3['curves']=dict(rho=rho.tolist(),neg=resp(v,(v>=q[0])&(r<0),60).tolist(),pos=resp(v,(v>=q[0])&(r>0),60).tolist())
    print('T3',nm,{k:(round(x['est'],2),[round(c,2) for c in x['ci']]) if isinstance(x,dict) else x for k,x in T3[nm].items()})
for lab,vv in [('VIX',V.values),('VIX2',V.values**2)]:
    T3[lab],_=t3(vv); print('T3',lab,{k:(round(x['est'],2),[round(c,2) for c in x['ci']]) if isinstance(x,dict) else x for k,x in T3[lab].items()})
H={}
for nm,(a,b) in PER.items():
    r=m.loc[a:b].values; v=np.abs(r); q=np.percentile(v,[90,99]); H[nm]={}
    for K_ in [20,40,60,120]:
        s=acf(v,K_).sum(); H[nm][K_]=dict(top1=float(resp(v,v>=q[1],K_).sum()/s),neg=float(resp(v,(v>=q[0])&(r<0),K_).sum()/s),pos=float(resp(v,(v>=q[0])&(r>0),K_).sum()/s))
    print('H',nm,H[nm])
T3['horizons']=H; R['T3']=T3
json.dump(R,open('results2.json','w'),indent=1)
