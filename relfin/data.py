"""Market registry and canonical loaders.

All curves are returned in basis points. Raw files live in data/raw/<market>/ (see data/README.md
for sources, licences and download scripts). Nothing here downloads anything."""
import csv, json, os, hashlib, datetime as dt
from dataclasses import dataclass
import numpy as np

ROOT = os.environ.get('RELFIN_DATA', os.path.join(os.path.dirname(__file__), '..', 'data'))
RAW = os.path.join(ROOT, 'raw')

MARKETS = {
    # name: curve file, unit of the file, native frequency, tenor columns to use, policy file, first year of the test sample
    'DI':       dict(curve='br/di_zero_daily.csv', unit='pct', freq='D', cols=['0.2500', '0.5000', '1.0000', '2.0000', '3.0000', '5.0000', '7.0000', '10.0000'],
                     tenors=[.25, .5, 1, 2, 3, 5, 7, 10], policy='br/selic_target_changes.csv', start=2006, label='Brazil DI (B3)'),
    'UST':      dict(curve='us/ust_cmt_daily.csv', unit='pct', freq='D', cols=['0.25', '0.5', '1', '2', '3', '5', '7', '10', '20', '30'],
                     tenors=[.25, .5, 1, 2, 3, 5, 7, 10, 20, 30], policy='us/fed_target_changes.csv', start=1998, label='US Treasuries (H.15 CMT)'),
    'Canada':   dict(curve='ca/boc_zero_weekly.csv', unit='bp', freq='W', cols=['0.25', '0.5', '1', '2', '3', '5', '7', '10', '20', '30'],
                     tenors=[.25, .5, 1, 2, 3, 5, 7, 10, 20, 30], policy='ca/boc_policy_rate.csv', start=2005, label='Canada (BoC zero curve)'),
    'Chile':    dict(curve='cl/bcch_spc_weekly.csv', unit='bp', freq='W', cols=['0.25', '0.5', '1', '2', '3', '4', '5', '10'],
                     tenors=[.25, .5, 1, 2, 3, 4, 5, 10], policy='cl/bcch_tpm.csv', start=2009, label='Chile (BCCh camara swaps)'),
    'UK':       dict(curve='uk/boe_glc_nominal_spot_daily.csv', unit='pct', freq='D', cols=['0.5000', '1.0000', '2.0000', '3.0000', '5.0000', '7.0000', '10.0000'],
                     tenors=[.5, 1, 2, 3, 5, 7, 10], policy='uk/bank_rate_changes.csv', start=1998, label='UK gilts (BoE fitted curve)'),
    'Colombia': dict(curve='co/banrep_weekly.csv', unit='bp', freq='W', cols=['ibr_1m', 'ibr_3m', 'tes_1y', 'tes_5y', 'tes_10y'],
                     tenors=[1 / 12, .25, 1, 5, 10], policy='co/banrep_policy_rate.csv', start=2013, label='Colombia (IBR + TES zero, partial)'),
}
CORE = ['DI', 'UST', 'Canada', 'Chile']          # markets with full curves and swap/zero data of good quality

def _date(s):
    return dt.date.fromisoformat(s)

def read_csv(rel):
    with open(os.path.join(RAW, rel)) as f:
        r = list(csv.reader(f))
    return r[0], r[1:]

def load_changes(rel):
    _, rows = read_csv(rel)
    return sorted((_date(a), float(b)) for a, b in rows)

@dataclass
class Curve:
    name: str
    dates: np.ndarray
    T: np.ndarray
    Z: np.ndarray            # bp
    freq: str                # 'D' or 'W'
    policy: list

    def weekly(self):
        if self.freq == 'W':
            return self
        m = np.array([d.weekday() == 2 for d in self.dates])
        return Curve(self.name, self.dates[m], self.T, self.Z[m], 'W', self.policy)

    def between(self, a, b, complete=True):
        m = np.array([a <= d <= b for d in self.dates])
        Z, D = self.Z[m], self.dates[m]
        if complete:
            ok = np.isfinite(Z).all(1); Z, D = Z[ok], D[ok]
        return Curve(self.name, D, self.T, Z, self.freq, self.policy)

    def year(self, y):
        return self.between(dt.date(y, 1, 1), dt.date(y, 12, 31))

    def changes(self):
        return np.diff(self.Z, axis=0)

    @property
    def per_year(self):
        return 252 if self.freq == 'D' else 52

def load(name):
    m = MARKETS[name]
    head, rows = read_csv(m['curve'])
    idx = [head.index(c) for c in m['cols']]
    D = np.array([_date(r[0]) for r in rows])
    Z = np.array([[float(r[i]) if r[i] != '' else np.nan for i in idx] for r in rows])
    if m['unit'] == 'pct':
        Z = Z * 100.0
    return Curve(name, D, np.array(m['tenors'], float), Z, m['freq'], load_changes(m['policy']))

def verify_checksums():
    ref = json.load(open(os.path.join(ROOT, 'checksums.json')))
    bad = [k for k, h in ref.items() if not os.path.exists(os.path.join(RAW, k))
           or hashlib.sha256(open(os.path.join(RAW, k), 'rb').read()).hexdigest() != h]
    return bad
