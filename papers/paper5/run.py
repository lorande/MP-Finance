"""Paper 5: rebuild every number and figure. Run from any directory: python papers/paper5/run.py
Order matters: final3 reads results2.json, final4 reads results3.json, figs2 reads results2/bands*.json.
Each script fixes its own random seed, so the JSON files are reproduced exactly with the frozen data vintage."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..'))
from relfin import data
need = ['french/F-F_Research_Data_Factors_daily_CSV.zip', 'french/12_Industry_Portfolios_daily_CSV.zip',
        'french/49_Industry_Portfolios_daily_CSV.zip', 'cboe/VIX_History.csv']
bad = [k for k in data.verify_checksums() if k in need]
if bad and not os.environ.get('RELFIN_SKIP_CHECKSUMS'):
    print('Checksum mismatch or missing raw files:', bad); sys.exit(1)
for f in ['final2.py', 'final3.py', 'early.py', 'final4.py', 'final5.py', 'bands.py', 'figs2.py']:
    print('\n=== ' + f, flush=True)
    r = subprocess.run([sys.executable, '-W', 'ignore', f], cwd=here)
    if r.returncode: sys.exit(r.returncode)
