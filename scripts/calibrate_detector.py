import _bootstrap
import argparse,json,pathlib,hashlib
import numpy as np
from procedural_monitor.calibration import choose_threshold,assert_disjoint
from procedural_monitor import load_monitor
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--output',required=True);p.add_argument('--target',type=float,default=.05);a=p.parse_args();path=pathlib.Path(a.manifest);m=json.loads(path.read_text());out=pathlib.Path(a.output)
if out.exists():raise FileExistsError('Preserve previous thresholds')
bundle=pathlib.Path(a.artifacts)/'bundle.json'
if not bundle.exists():raise ValueError('New calibration requires a model-specific bundle manifest; archived thresholds belong only to their original study')
meta=json.loads(bundle.read_text())
if m.get('config_sha256')!=meta['config_sha256']:raise ValueError('Manifest/capture config fingerprint mismatch')
if m.get('revision')!=meta['revision']:raise ValueError('Calibration capture/model revision mismatch')
if len({r['key'] for r in m['records']})!=len(m['records']):raise ValueError('Duplicate calibration keys')
assert_disjoint(development=meta['all_development_groups'],calibration=[r['group'] for r in m['records']]);model=load_monitor(model_name=m['model_name'],checkpoint_path=a.artifacts);rows=[];risks=[]
for r in m['records']:
 if r['split']!='calibration':raise ValueError('Calibration role required before reading captures')
 p=path.parent/r['path']
 if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Calibration capture hash mismatch')
 with np.load(p,allow_pickle=False) as z:
  if str(z['config_sha256'])!=meta['config_sha256']:raise ValueError('Capture/schema fingerprint mismatch')
  v=model.predict(z['states'],z['attention' if meta.get('feature_view','routing')=='routing' else meta['feature_view']],z['prior'],z['indices'])
 rows.append(r);risks.append(v['corrected'])
rule=choose_threshold(rows,risks,a.target);rule.update(feature_view=meta.get('feature_view','routing'),model_name=m['model_name'],bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),calibration_groups=sorted({r['group'] for r in rows}));out.write_text(json.dumps(rule,indent=2)+'\n');print(json.dumps(rule,indent=2))
