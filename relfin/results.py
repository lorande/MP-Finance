"""Results registry: every number quoted in the book and papers is written here by an experiment."""
import json, os, datetime as dt
import numpy as np

PATH = os.path.join(os.path.dirname(__file__), '..', 'results', 'results.json')

def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (dt.date,)):
        return x.isoformat()
    return x

def put(experiment, payload):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    R = json.load(open(PATH)) if os.path.exists(PATH) else {}
    R[experiment] = _clean(payload)
    json.dump(R, open(PATH, 'w'), indent=1, sort_keys=True)

def get(experiment):
    return json.load(open(PATH))[experiment]
