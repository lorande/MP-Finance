import os, sys, datetime as dt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from relfin import data, clock, policy, bridge, hjm, results, stats
try:
    from relfin import volvol
except ImportError:          # public edition
    volvol = None

def weekly(name):
    return data.load(name).weekly()

def tau_before(curve, year, years=12):
    return policy.tau_c(curve.policy, dt.date(year - 1, 12, 31), years=years)


def P(*a):
    print(*a, flush=True)
