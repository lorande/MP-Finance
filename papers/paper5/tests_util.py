import numpy as np
rng=np.random.default_rng(7)
PER={'1926-62':('1926','1962'),'1963-99':('1963','1999'),'2000-26':('2000','2026')}
def sboot(n,L=60):
    idx=np.empty(n,int); i=0
    while i<n:
        s=rng.integers(0,n); l=rng.geometric(1/L); k=min(l,n-i)
        idx[i:i+k]=(s+np.arange(k))%n; i+=k
    return idx
def ci(x): return [float(np.percentile(x,2.5)),float(np.percentile(x,97.5))]
