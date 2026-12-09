"""Apply a frozen target-model bundle and separately frozen threshold; no fitting."""
import _bootstrap
import argparse,json,pathlib,hashlib
import numpy as np
from procedural_monitor import load_monitor
from procedural_monitor.monitoring import trigger
from procedural_monitor.metrics import summary
from procedural_monitor.calibration import assert_disjoint
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--thresholds',required=True);a=p.parse_args();path=pathlib.Path(a.manifest);m=json.loads(path.read_text());rule=json.load(open(a.thresholds));bundle=pathlib.Path(a.artifacts)/'bundle.json';meta=json.loads(bundle.read_text())
if m.get('config_sha256')!=meta['config_sha256']:raise ValueError('Manifest/capture config fingerprint mismatch')
if m.get('revision')!=meta['revision']:raise ValueError('Evaluation capture/model revision mismatch')
if len({r['key'] for r in m['records']})!=len(m['records']):raise ValueError('Duplicate evaluation keys')
if hashlib.sha256(bundle.read_bytes()).hexdigest()!=rule['bundle_sha256'] or m['model_name']!=rule['model_name']:raise ValueError('Frozen threshold/model binding mismatch')
assert_disjoint(development=meta['all_development_groups'],calibration=rule['calibration_groups'],evaluation=[r['group'] for r in m['records']]);model=load_monitor(model_name=m['model_name'],checkpoint_path=a.artifacts);rows=[]
for r in m['records']:
 if r['split']!='evaluation':raise ValueError('Explicit evaluation manifest required')
 p=path.parent/r['path']
 if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Capture hash mismatch')
 with np.load(p,allow_pickle=False) as z:
  if str(z['config_sha256'])!=meta['config_sha256']:raise ValueError('Capture/schema fingerprint mismatch')
  v=model.predict(z['states'],z['attention' if meta.get('feature_view','routing')=='routing' else meta['feature_view']],z['prior'],z['indices'])['corrected']
 t=trigger(v,r['end'],rule);rows.append(dict(r,trigger=t,early=t is not None and t<r['end']))
print(json.dumps(dict(feature_view=meta.get('feature_view','routing'),nominal_target=rule['target'],achieved=summary(rows)),indent=2))
