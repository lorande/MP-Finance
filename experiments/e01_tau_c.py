"""E01. Persistence of the policy direction tau_c by market (measured outside the curve)."""
from _common import *
out = {}
for n in data.MARKETS:
    c = data.load(n)
    full = policy.tau_c(c.policy, dt.date(2026, 12, 31), start=dt.date(2015, 1, 1))
    rolling = {y: policy.tau_c(c.policy, dt.date(y - 1, 12, 31)) for y in range(2005, 2027)}
    out[n] = dict(tau_c_2015_2026=full, rolling_12y_before_year=rolling)
    P(f'{n:9s} tau_c(2015-26) = {full:.2f} y | rolling 12y: ' + ' '.join(f'{y}:{v:.2f}' for y, v in rolling.items() if y % 5 == 0))
results.put('e01_tau_c', out)
