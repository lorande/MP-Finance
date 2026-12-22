"""Download the public series used by the papers and the book and write them in the canonical format of
data/raw/<market>/ (see data/README.md). Series whose terms forbid redistribution are downloaded by you, for your own
use, from the institution that publishes them; nothing here is redistributed.

Usage:  python scripts/fetch_data.py [--only br,us,uk,ca,french,cboe] [--b3 PRE_FILE DI1_FILE]
Files that need a login or a licence (B3, Banco Central de Chile, Banco de la Republica, the BoE and BoC surveys)
are listed at the end with instructions. A new download will not match data/checksums.json exactly: set
RELFIN_SKIP_CHECKSUMS=1, and expect results that differ slightly from the frozen vintage of 12 Dec 2026."""
import argparse, csv, datetime as dt, io, json, os, sys, urllib.request, zipfile

RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
UA = {'User-Agent': 'Mozilla/5.0 (research; github.com/lorande/mp-finance)'}

def get(url, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        b = r.read()
    return b if binary else b.decode('utf-8', 'replace')

def write_csv(rel, header, rows):
    p = os.path.join(RAW, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(header); w.writerows(rows)
    print('wrote', rel, len(rows), 'rows')

def changes(series):
    out, last = [], None
    for d, v in series:
        if v != last: out.append((d, v)); last = v
    return out

# ---------------------------------------------------------------- Brazil (BCB, ODbL)
def sgs(code, start=dt.date(2000, 1, 1)):
    out, a = [], start
    while a <= dt.date.today():
        b = min(dt.date(a.year + 9, 12, 31), dt.date.today())
        url = (f'https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json'
               f'&dataInicial={a:%d/%m/%Y}&dataFinal={b:%d/%m/%Y}')
        out += [(dt.datetime.strptime(x['data'], '%d/%m/%Y').date(), float(x['valor'])) for x in json.loads(get(url))]
        a = b + dt.timedelta(days=1)
    return out

def brazil():
    write_csv('br/selic_target_changes.csv', ['date', 'rate'], [(d.isoformat(), f'{v:g}') for d, v in changes(sgs(432))])
    cop = json.loads(get('https://www.bcb.gov.br/api/servico/sitebcb/historicotaxasjuros'))
    items = cop.get('conteudo', cop) if isinstance(cop, dict) else cop
    rows = sorted({(str(x.get('DataReuniaoCopom') or x.get('dataReuniaoCopom'))[:10], int(x.get('NumeroReuniaoCopom') or x.get('numeroReuniaoCopom'))) for x in items})
    write_csv('br/copom_meetings.csv', ['date', 'meeting'], [r for r in rows if r[0] >= '2003-01-01'])
    base = 'https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/'
    sel = json.loads(get(base + "ExpectativasMercadoSelic?$filter=baseCalculo%20eq%200%20and%20Data%20ge%20'2018-01-01'"
                         '&$select=Data,Reuniao,Mediana&$format=json&$top=1000000'))['value']
    ann = json.loads(get(base + "ExpectativasMercadoAnuais?$filter=Indicador%20eq%20'Selic'%20and%20baseCalculo%20eq%200"
                         "%20and%20Data%20ge%20'2000-01-01'&$select=Data,DataReferencia,Mediana&$format=json&$top=1000000"))['value']
    S, A = {}, {}
    for x in sel: S.setdefault(x['Data'], {})[x['Reuniao']] = x['Mediana']
    for x in ann: A.setdefault(x['Data'], {})[str(x['DataReferencia'])] = x['Mediana']
    p = os.path.join(RAW, 'br/focus_selic_medians_2018_2026.json')
    json.dump({'sel': S, 'ann': {d: v for d, v in A.items() if d >= '2018-01-01'}}, open(p, 'w'))
    write_csv('br/focus_selic_annual_medians.csv', ['date', 'year', 'median'],
              sorted((d, y, v) for d, yy in A.items() for y, v in yy.items()))
    print('note: br/focus_expected_avg_cdi_2003_2017.csv is derived from the annual medians; see data/README.md')

def b3_curve(pre_file, di1_file):
    """Canonical br/di_zero_daily.csv (percent) from your own B3 files: the PRE reference curve (2003-2017; columns
    refdate, biz_days, r_252) and DI1 settlements (2018-; columns TradDt, TckrSymb, AdjstdQtTax), with the Selic
    target minus 10 bp as the overnight point. Flat-forward interpolation on business days (ANBIMA-like calendar)."""
    import numpy as np, pandas as pd, holidays
    H = holidays.financial_holidays('BVMF', years=range(2000, 2045))
    hol = np.array(sorted(d for d, n in H.items() if (d.month, d.day) not in [(12, 24), (12, 31), (1, 25), (7, 9)]), dtype='datetime64[D]')
    T = [1 / 12, .25, .5, 1, 2, 3, 5, 7, 10]; grid = np.array([round(t * 252) for t in T], float)
    def interp(n, r):
        o = np.argsort(n); n, r = np.asarray(n, float)[o], np.asarray(r, float)[o]
        lp = np.interp(grid, n, -np.log1p(r) * n / 252, left=np.nan, right=np.nan); return np.expm1(-lp * 252 / grid) * 100
    sel = pd.read_csv(os.path.join(RAW, 'br/selic_target_changes.csv'), parse_dates=['date']).set_index('date').rate
    sel = sel.reindex(pd.date_range(sel.index[0], dt.date.today())).ffill()
    rows = []
    p = pd.read_csv(pre_file, usecols=['refdate', 'biz_days', 'r_252'], parse_dates=['refdate']).dropna()
    for d, g in p.groupby('refdate'): rows.append([d.date().isoformat()] + list(interp(g.biz_days, g.r_252)))
    f = pd.read_parquet(di1_file) if di1_file.endswith('.parquet') else pd.read_csv(di1_file)
    f = f[f.TckrSymb.str.fullmatch(r'DI1[FGHJKMNQUVXZ]\d{2}', na=False)].dropna(subset=['AdjstdQtTax'])
    f['TradDt'] = pd.to_datetime(f.TradDt); f = f[f.TradDt >= '2018-01-01']
    mon = dict(zip('FGHJKMNQUVXZ', range(1, 13)))
    mat = [np.busday_offset(np.datetime64(f'{2000 + int(t[-2:])}-{mon[t[3]]:02d}-01'), 0, roll='forward', holidays=hol) for t in f.TckrSymb]
    f['n'] = np.busday_count(f.TradDt.values.astype('datetime64[D]'), np.array(mat, dtype='datetime64[D]'), holidays=hol)
    for d, g in f[f.n >= 1].groupby('TradDt'):
        rows.append([d.date().isoformat()] + list(interp(np.r_[1, g.n], np.r_[sel.asof(d) - .10, g.AdjstdQtTax] / 100)))
    write_csv('br/di_zero_daily.csv', ['date'] + [f'{t:.4f}' for t in T],
              [[r[0]] + ['' if x != x else f'{x:.6f}' for x in r[1:]] for r in rows])

# ---------------------------------------------------------------- United States
FRED = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id='
def fred(ids):
    rows = list(csv.reader(io.StringIO(get(FRED + ','.join(ids)))))
    return rows[0], rows[1:]

def us():
    ids = ['DGS3MO', 'DGS6MO', 'DGS1', 'DGS2', 'DGS3', 'DGS5', 'DGS7', 'DGS10', 'DGS20', 'DGS30']
    h, rows = fred(ids)
    write_csv('us/ust_cmt_daily.csv', ['date', '0.25', '0.5', '1', '2', '3', '5', '7', '10', '20', '30'],
              [[r[0]] + ['' if x in ('.', '') else x for x in r[1:]] for r in rows])
    _, old = fred(['DFEDTAR']); _, up = fred(['DFEDTARU']); _, lo = fred(['DFEDTARL'])
    s = [(r[0], float(r[1])) for r in old if r[1] not in ('.', '')]
    lo = dict((r[0], r[1]) for r in lo)
    s += [(r[0], (float(r[1]) + float(lo[r[0]])) / 2) for r in up if r[1] not in ('.', '') and lo.get(r[0], '.') not in ('.', '')]
    write_csv('us/fed_target_changes.csv', ['date', 'rate'], [(d, f'{v:g}') for d, v in changes(sorted(s))])
    import openpyxl
    b = get('https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/'
            'data-files/files/median_tbill_level.xlsx', binary=True)
    ws = openpyxl.load_workbook(io.BytesIO(b), read_only=True).active
    it = ws.iter_rows(values_only=True); head = [str(x) for x in next(it)]
    cols = ['TBILL1', 'TBILL2', 'TBILL3', 'TBILL4', 'TBILL5', 'TBILL6', 'TBILLA', 'TBILLB', 'TBILLC', 'TBILLD']
    out = []
    for r in it:
        if r[0] is None: continue
        k = f'{int(r[0]) % 100:02d}Q{int(r[1])}'
        out.append([k] + ['' if r[head.index(c)] in (None, '#N/A') else r[head.index(c)] for c in cols])
    write_csv('us/spf_tbill3_median.csv', ['quarter'] + cols, out)

# ---------------------------------------------------------------- United Kingdom (OGL)
def boe_glc(zip_path=None):
    import openpyxl
    b = open(zip_path, 'rb').read() if zip_path else get(
        'https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/glcnominalddata.zip', binary=True)
    z = zipfile.ZipFile(io.BytesIO(b)); rows = {}; allm = set()
    for name in sorted(z.namelist()):
        if not name.endswith('.xlsx') or any(y in name for y in ('1979', '1985', '1990')): continue
        wb = openpyxl.load_workbook(io.BytesIO(z.read(name)), read_only=True, data_only=True)
        ws = wb[[n for n in wb.sheetnames if n.startswith('4.')][0]]; mats = None
        for r in ws.iter_rows(values_only=True):
            if r[0] == 'years:': mats = list(r[1:]); allm |= {m for m in mats if m is not None}; continue
            if isinstance(r[0], dt.datetime) and mats and r[0].year >= 1998 and any(x is not None for x in r[1:]):
                rows[r[0].date()] = {m: x for m, x in zip(mats, r[1:]) if m is not None and x is not None}
    mats = sorted(allm)
    write_csv('uk/boe_glc_nominal_spot_daily.csv', ['date'] + [f'{m:.4f}' for m in mats],
              [[d.isoformat()] + ['' if m not in v else f'{v[m]:.6f}' for m in mats] for d, v in sorted(rows.items())])

def uk():
    boe_glc()
    t = get('https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom=01/Jan/1975'
            '&Dateto=now&SeriesCodes=IUDBEDR&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N')
    s = []
    for r in list(csv.reader(io.StringIO(t)))[1:]:
        try: s.append((dt.datetime.strptime(r[0], '%d %b %Y').date().isoformat(), float(r[1])))
        except (ValueError, IndexError): pass
    write_csv('uk/bank_rate_changes.csv', ['date', 'rate'], [(d, f'{v:g}') for d, v in changes(sorted(s))])

# ---------------------------------------------------------------- Canada (free with attribution)
def ca():
    """Zero-coupon curves (decimals, 0.25-30y) sampled on Wednesdays, in bp; policy rate: prime rate minus 2.25 pp
    before 21 Apr 2009 (the prime moved one-for-one with the target) and the target for the overnight rate after."""
    t = get('https://www.bankofcanada.ca/stats/results/csv?lookupPage=lookup_yield_curve.php&startRange=1986-01-01&searchRange=all')
    rows = [[c.strip() for c in l.split(',')] for l in t.strip().split('\n')]
    H = rows[0]; want = ['ZC025YR', 'ZC050YR', 'ZC100YR', 'ZC200YR', 'ZC300YR', 'ZC500YR', 'ZC700YR', 'ZC1000YR', 'ZC2000YR', 'ZC3000YR']
    ix = [H.index(w) for w in want]; out = []
    for r in rows[1:]:
        d = dt.date.fromisoformat(r[0])
        if d.year < 2004 or d.weekday() != 2: continue
        out.append([r[0]] + ['' if r[i] in ('na', '') else f'{float(r[i]) * 1e4:.1f}' for i in ix])
    write_csv('ca/boc_zero_weekly.csv', ['date', '0.25', '0.5', '1', '2', '3', '5', '7', '10', '20', '30'], out)
    pr = json.loads(get('https://www.bankofcanada.ca/valet/observations/V80691311/json?start_date=1985-01-01'))['observations']
    tg = json.loads(get('https://www.bankofcanada.ca/valet/observations/V39079/json?start_date=2009-01-01'))['observations']
    s = [(o['d'], float(o['V80691311']['v']) - 2.25) for o in pr if o.get('V80691311') and o['d'] < '2009-04-21']
    s += [(o['d'], float(o['V39079']['v'])) for o in tg if o.get('V39079')]
    write_csv('ca/boc_policy_rate.csv', ['date', 'rate'], [(d, f'{v:g}') for d, v in changes(s)])

# ---------------------------------------------------------------- equities and VIX
FRENCH = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
def french():
    for n in ['F-F_Research_Data_Factors_daily_CSV.zip', '5_Industry_Portfolios_daily_CSV.zip', '12_Industry_Portfolios_daily_CSV.zip',
              '17_Industry_Portfolios_daily_CSV.zip', '30_Industry_Portfolios_daily_CSV.zip', '49_Industry_Portfolios_daily_CSV.zip']:
        p = os.path.join(RAW, 'french', n); os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, 'wb').write(get(FRENCH + n, binary=True)); print('wrote french/' + n)

def cboe():
    p = os.path.join(RAW, 'cboe', 'VIX_History.csv'); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'wb').write(get('https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv', binary=True)); print('wrote cboe/VIX_History.csv')

MANUAL = """
Files to obtain yourself (login, licence or no stable endpoint):
  br/di_zero_daily.csv          B3 PRE curve and DI1 settlements (B3 licence); then: fetch_data.py --b3 PRE.csv DI1.parquet
  br/focus_expected_avg_cdi_2003_2017.csv   derived from br/focus_selic_annual_medians.csv (see relfin/premium.py)
  uk/boe_market_participants_survey.txt     BoE Market Participants Survey, median Bank Rate path by meeting
  ca/boc_market_participants_survey.txt   Bank of Canada website
  cl/*.csv                      Banco Central de Chile BDE (registered API user; personal or internal use)
  co/*.csv                      Banco de la Republica (IBR, TES zero-coupon, policy rate)
"""

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='br,us,uk,ca,french,cboe')
    ap.add_argument('--b3', nargs=2, metavar=('PRE', 'DI1')); ap.add_argument('--boe-zip')
    a = ap.parse_args()
    if a.b3: b3_curve(*a.b3); sys.exit()
    if a.boe_zip: boe_glc(a.boe_zip); sys.exit()
    jobs = dict(br=brazil, us=us, uk=uk, ca=ca, french=french, cboe=cboe)
    for k in a.only.split(','):
        try: jobs[k]()
        except Exception as e: print(f'{k}: failed ({e}); download it manually, see data/README.md')
    print(MANUAL)
