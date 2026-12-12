"""Run every experiment in order and rebuild results/results.json and results/tables.md."""
import subprocess, sys, os, glob
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from relfin import data
bad = data.verify_checksums()
if bad:
    print('Checksum mismatch or missing raw files:', bad); sys.exit(1)
for f in sorted(glob.glob(os.path.join(here, 'experiments', 'e[0-9][0-9]_*.py'))):
    print('\n=== ' + os.path.basename(f), flush=True)
    r = subprocess.run([sys.executable, '-W', 'ignore', f], cwd=os.path.join(here, 'experiments'))
    if r.returncode: sys.exit(r.returncode)
subprocess.run([sys.executable, os.path.join(here, 'make_tables.py')])
