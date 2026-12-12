"""Survey-based term premia: premium(T) = zero rate(T) - expected average policy rate over [0, T] from a survey.
Each builder returns (dates, tenors, premium [bp], zero [bp], expected [bp]).
Conventions (documented approximations):
- DI 2018-26: Focus medians by Copom meeting, then year-end medians; CDI = Selic - 10 bp; convexity removed.
- DI 2003-17: expected average CDI by tenor built from Focus year-end medians (frozen derived file).
- UST: SPF median 3-month T-bill path (quarters, then annual averages); T-bill proxies the policy rate.
- UK: BoE Market Participants Survey Bank Rate path (step function by meeting).
- Canada: BoC Market Participants Survey path, converging to the neutral rate over two years after the last point.
- Chile: BCCh EEE (next meeting, following meeting, 11 and 23 months), linear between knots."""
import json, re, os, datetime as dt
import numpy as np
from scipy.integrate import quad
from . import data
from .policy import rate_at

def _on_or_after(D, d, max_days):
    j = np.searchsorted(D, d)
    return j if j < len(D) and (D[j] - d).days <= max_days else None

def _on_or_before(D, d, max_days):
    j = np.searchsorted(D, d, side='right') - 1
    return j if j >= 0 and (d - D[j]).days <= max_days else None

# ---------------- Brazil
def di_2003_2017():
    head, rows = data.read_csv('br/focus_expected_avg_cdi_2003_2017.csv')
    T = np.array([float(x) for x in head[1:]])
    c = data.load('DI'); k = [int(np.argmin(abs(c.T - t))) for t in T]
    D, P, Y, E = [], [], [], []
    for r in rows:
        d = dt.date.fromisoformat(r[0]); j = _on_or_before(c.dates, d, 4)
        if j is None or not np.isfinite(c.Z[j, k]).all(): continue
        e = np.array([float(x) for x in r[1:]])          # already in bp
        D.append(d); Y.append(c.Z[j, k]); E.append(e); P.append(c.Z[j, k] - e)
    return np.array(D), T, np.array(P), np.array(Y), np.array(E)

def di_2018_2026(step_days=7):
    F = json.load(open(os.path.join(data.RAW, 'br/focus_selic_medians_2018_2026.json'))); sel, ann = F['sel'], F['ann']
    c = data.load('DI'); T = c.T
    def mdate(lbl):
        k, y = lbl[1:].split('/'); return dt.date(int(y), 1, 1) + dt.timedelta(days=int(round(28 + (int(k) - 1) * 45.6)) + 1)
    dec = {}
    for d in sorted(sel):
        D0 = dt.date.fromisoformat(d)
        for lbl, v in sel[d].items():
            if mdate(lbl) > D0: dec[lbl] = (D0, v)
    decided = sorted((mdate(l), v) for l, (D0, v) in dec.items())
    Im = quad(lambda v: (2 * np.sqrt(v) / (1 + v)), 0, 1)[0]
    fdates = sorted(sel); fpos = 0; out = []
    idx = [i for i in range(63, len(c.dates)) if np.isfinite(c.Z[i]).all() and c.dates[i] >= dt.date(2018, 1, 1)][::5]
    for i in idx:
        D0 = c.dates[i]; d = D0.isoformat()
        while fpos + 1 < len(fdates) and fdates[fpos + 1] <= d: fpos += 1
        fd = fdates[fpos]
        if fd > d or (D0 - dt.date.fromisoformat(fd)).days > 7: continue
        cur = [v for md, v in decided if md <= D0]
        if not cur: continue
        cur = cur[-1]
        meet = sorted((mdate(l), v) for l, v in sel[fd].items() if mdate(l) > D0)
        yend = sorted((dt.date(int(y), 12, 31), v) for y, v in ann[fd].items())
        def selic_at(t):
            if meet and t < meet[-1][0]:
                v = cur
                for md, mv in meet:
                    if md <= t: v = mv
                return v
            pts = [(meet[-1][0], meet[-1][1])] if meet else [(D0, cur)]
            pts += [(a, b) for a, b in yend if a > pts[0][0]]
            return np.interp((t - D0).days, [(p[0] - D0).days for p in pts], [p[1] for p in pts])
        grid = [D0 + dt.timedelta(days=k) for k in range(0, int(10.2 * 365), 7)]
        lp = np.log1p((np.array([selic_at(t) for t in grid]) - 0.10) / 100)
        sig = np.diff(c.Z[i - 63:i + 1], axis=0).std(0) * np.sqrt(252) / 1e4
        e, p = [], []
        for k, t in enumerate(T):
            n = max(1, int(round(t * 365 / 7))); ye = np.exp(lp[:n].mean()) - 1
            conv = sig[k] ** 2 * t ** 2 * Im / 6
            e.append(ye * 1e4); p.append(c.Z[i, k] - ye * 1e4 - conv * 1e4)
        out.append((D0, np.array(p), c.Z[i].copy(), np.array(e)))
    D = np.array([o[0] for o in out]); P = np.array([o[1] for o in out]); Y = np.array([o[2] for o in out]); E = np.array([o[3] for o in out])
    return D, T, P, Y, E

# ---------------- United States (SPF)
def ust_spf():
    c = data.load('UST'); head, rows = data.read_csv('us/spf_tbill3_median.csv'); out = []
    for r in rows:
        k = r[0]; y = 2000 + int(k[:2]) if int(k[:2]) < 50 else 1900 + int(k[:2]); q = int(k[3])
        vals = [None if x == '' else float(x) for x in r[1:]]
        if vals[1] is None: continue
        t0 = dt.date(y, 3 * (q - 1) + 2, 10)
        m = np.array([(t0 - dt.timedelta(days=9)) <= d <= t0 for d in c.dates])
        if m.sum() == 0: continue
        yc = np.nanmean(c.Z[m], axis=0)
        qmid = lambda j: (dt.date(y, 3 * (q - 1) + 1, 1) + dt.timedelta(days=int(91.3 * j + 45)) - t0).days / 365.25
        pts = [(0.0, yc[0] / 100)] + [(qmid(j), vals[1 + j]) for j in range(5) if vals[1 + j] is not None]
        for j, ix in [(1, 7), (2, 8), (3, 9)]:
            if vals[ix] is not None: pts.append(((dt.date(y + j, 7, 1) - t0).days / 365.25, vals[ix]))
        pts = sorted(pts); xs = np.array([p[0] for p in pts]); vs = np.array([p[1] for p in pts]) * 100
        out.append((t0, yc, xs, vs))
    return out

def ust_premium(a, b, tenors):
    c = data.load('UST'); idx = [int(np.argmin(abs(c.T - t))) for t in tenors]; S = [o for o in ust_spf() if a <= o[0] <= b]
    E = np.array([[np.interp(np.linspace(0, t, 200), xs, vs).mean() for t in tenors] for _, _, xs, vs in S])
    Y = np.array([yc[idx] for _, yc, _, _ in S])
    return np.array([o[0] for o in S]), np.array(tenors, float), Y - E, Y, E

# ---------------- United Kingdom (BoE MPS)
MON = {m: i + 1 for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}
def _uk_date(s):
    s = s.strip().replace('.', '')
    m = re.match(r'(\d+)\s+([A-Za-z]+)\s+(\d{4})$', s)
    if m: return dt.date(int(m.group(3)), MON[m.group(2)[:3].lower()], int(m.group(1)))
    m = re.match(r'End-Q(\d) (\d{4})$', s)
    if m: return dt.date(int(m.group(2)), 3 * int(m.group(1)), 28)
    m = re.match(r'End-(\d{4}) Q(\d)$', s)
    if m: return dt.date(int(m.group(1)), 3 * int(m.group(2)), 28)
    m = re.match(r'(?:\d+Y|18 months ahead)\(([A-Za-z]+) (\d{4})\)$', s)
    if m: return dt.date(int(m.group(2)), MON[m.group(1)[:3].lower()], 15)
    raise ValueError(s)

def uk_premium(tenors=(1, 2, 3, 5)):
    c = data.load('UK'); full = c; head, rows = data.read_csv('uk/boe_glc_nominal_spot_daily.csv')
    T_all = np.array([float(x) for x in head[1:]]); Z_all = np.array([[float(x) if x else np.nan for x in r[1:]] for r in rows]) * 100
    D_all = np.array([dt.date.fromisoformat(r[0]) for r in rows]); idx = [int(np.argmin(abs(T_all - t))) for t in tenors]
    out = []
    for line in open(os.path.join(data.RAW, 'uk/boe_market_participants_survey.txt')).read().strip().split('\n'):
        tag, body = line.split('#'); pts = [(_uk_date(a), float(b)) for a, b in (p.split('~') for p in body.split('|'))]
        t0 = pts[0][0] - dt.timedelta(days=7); m = (D_all >= t0 - dt.timedelta(days=4)) & (D_all <= t0)
        if m.sum() == 0: continue
        y = np.nanmean(Z_all[m][:, idx], axis=0); dts = [p[0] for p in pts]; vals = [p[1] for p in pts]
        def bank(t):
            v = vals[0]
            for d, x in zip(dts, vals):
                if d <= t: v = x
            return v
        E = [np.mean([bank(t0 + dt.timedelta(days=int(k))) for k in np.linspace(0, T * 365.25, int(T * 52))]) * 100 for T in tenors]
        out.append((t0, y, np.array(E)))
    D = np.array([o[0] for o in out]); Y = np.array([o[1] for o in out]); E = np.array([o[2] for o in out]); ok = np.isfinite(Y - E).all(1)
    return D[ok], np.array(tenors, float), (Y - E)[ok], Y[ok], E[ok]

# ---------------- Canada (BoC MPS)
def canada_premium(tenors=(.5, 1, 2, 3, 5)):
    c = data.load('Canada'); mon = {m: i + 1 for i, m in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}
    idx = [int(np.argmin(abs(c.T - t))) for t in tenors]; out = []
    for line in open(os.path.join(data.RAW, 'ca/boc_market_participants_survey.txt')):
        parts = [p.strip() for p in line.split('|')]; N = float(parts[3].split('=v')[1]); pts = []
        for p in parts[2].split(','):
            lab, v = p.split('=v'); yy = 2000 + int(lab[:2]); t = lab[2:]
            pts.append((dt.date(yy, int(t[1]) * 3 - 1, 15) if t.startswith('Q') else dt.date(yy, mon[t], 25), float(v)))
        sd = dt.date(pts[0][0].year, pts[0][0].month, 3); last = pts[-1][0]; cur = rate_at(c.policy, sd)
        def path(d):
            vv = [v for dd, v in pts if dd <= d]; r = vv[-1] if vv else cur
            if d > last: f = min(1, (d - last).days / 730); r = pts[-1][1] * (1 - f) + N * f
            return r
        E = [np.mean([path(sd + dt.timedelta(days=i)) for i in range(0, int(T * 365.25), 7)]) * 100 for T in tenors]
        j = _on_or_after(c.dates, sd, 10)
        if j is None or not np.isfinite(c.Z[j, idx]).all(): continue
        out.append((c.dates[j], c.Z[j, idx], np.array(E)))
    out.sort(key=lambda o: o[0])
    D = np.array([o[0] for o in out]); Y = np.array([o[1] for o in out]); E = np.array([o[2] for o in out])
    return D, np.array(tenors, float), Y - E, Y, E

# ---------------- Chile (EEE)
def chile_premium(tenors=(.25, .5, 1, 2)):
    c = data.load('Chile'); idx = [int(np.argmin(abs(c.T - t))) for t in tenors]; head, rows = data.read_csv('cl/bcch_eee_tpm_monthly.csv')
    ok = np.isfinite(c.Z[:, idx]).all(1); DD, ZZ = c.dates[ok], c.Z[ok][:, idx]; out = []
    for r in rows:
        sd = dt.date.fromisoformat(r[0]).replace(day=10); v = [None if x == '' else float(x) for x in r[1:]]
        cur = rate_at(c.policy, sd); n1 = v[0]; n2 = v[1] if v[1] is not None else n1
        knots = [(0, cur), (0.04, cur), (0.05, n1), (0.13, n1), (0.14, n2), (11 / 12, v[2]), (23 / 12, v[3]), (30, v[3])]
        xs = np.array([k[0] for k in knots]); ys = np.array([k[1] for k in knots])
        E = [np.mean(np.interp(np.linspace(0, T, 200), xs, ys)) * 100 for T in tenors]
        j = _on_or_after(DD, sd, 10)
        if j is None: continue
        out.append((sd, ZZ[j], np.array(E)))
    D = np.array([o[0] for o in out]); Y = np.array([o[1] for o in out]); E = np.array([o[2] for o in out])
    return D, np.array(tenors, float), Y - E, Y, E
