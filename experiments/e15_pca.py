"""E15 (paper 2). Factor structure implied by the kernel: eigenvalue shares and loadings of the covariance
sigma sigma^T * K (K = bridge kernel, sigma = sample zero vols) vs the sample covariance of weekly changes, by year;
report median shares of the first three components and the angle between implied and sample loadings."""
from _common import *
out = {}
for n in data.CORE:
    c = weekly(n); y0 = data.MARKETS[n]['start']; T = c.T; rows = []
    for Y in range(y0 + 5, 2027):
        cy = c.year(Y)
        if len(cy.Z) < 30: continue
        w = cy.changes(); S = np.cov(w.T); s = np.sqrt(np.diag(S)); K = bridge.kernel(T, tau_before(c, Y)); Sk = np.outer(s, s) * K
        ev, V = np.linalg.eigh(S); ek, Vk = np.linalg.eigh(Sk); ev, V, ek, Vk = ev[::-1], V[:, ::-1], ek[::-1], Vk[:, ::-1]
        ang = [stats.angle(V[:, i], Vk[:, i]) for i in range(3)]
        rows.append(dict(Y=Y, share_sample=ev[:3] / ev.sum(), share_kernel=ek[:3] / ek.sum(), angle_deg=ang))
    g = lambda k: np.array([r[k] for r in rows])
    out[n] = dict(years=len(rows), median_share_sample=np.median(g('share_sample'), 0), median_share_kernel=np.median(g('share_kernel'), 0),
                  median_angle_deg=np.median(g('angle_deg'), 0), by_year=rows)
    o = out[n]; P(f"{n:7s} PC shares sample {np.round(o['median_share_sample']*100,1)}% | kernel {np.round(o['median_share_kernel']*100,1)}% | loading angles {np.round(o['median_angle_deg'],1)} deg")
results.put('e15_pca', out)
