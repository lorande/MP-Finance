"""Policy-rate paths and the persistence tau_c of the policy direction.

tau_c is measured outside the yield curve: from the autocorrelation of the sign of the
last policy move, sampled daily (business days), fitted as exp(-lag/tau_c) on lags of
1 to 12 months where the autocorrelation exceeds 0.05."""
import datetime as dt
import numpy as np

def step_daily(changes, a, b):
    """Business-day step path between dates a and b from a sorted list of (date, rate) changes."""
    changes = sorted(changes)
    days = [a + dt.timedelta(d) for d in range((b - a).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    out, j, cur = [], 0, None
    for d in days:
        while j < len(changes) and changes[j][0] <= d:
            cur = changes[j][1]; j += 1
        out.append(cur)
    return np.array(out, float)

def direction_persistence(path):
    d = np.diff(path)
    s = np.zeros(len(d)); last = 0.0
    for i, x in enumerate(d):
        if x != 0:
            last = np.sign(x)
        s[i] = last
    s = s[s != 0]
    s = s - s.mean()
    lags = np.arange(21, 1260, 21)
    ac = np.array([np.mean(s[:-L] * s[L:]) / np.var(s) for L in lags])
    m = ac > 0.05
    x, y = lags[m][:12] / 252.0, np.log(ac[m][:12])
    return -1.0 / np.polyfit(x, y, 1)[0]

def tau_c(changes, end, years=12, start=None):
    """Persistence of the policy direction using the `years` before `end` (falls back to full history)."""
    a = start or max(changes[0][0], end - dt.timedelta(days=int(365.25 * years)))
    try:
        return direction_persistence(step_daily(changes, a, end))
    except Exception:
        return direction_persistence(step_daily(changes, changes[0][0], changes[-1][0]))

def rate_at(changes, d):
    v = [r for t, r in changes if t <= d]
    return v[-1] if v else np.nan
