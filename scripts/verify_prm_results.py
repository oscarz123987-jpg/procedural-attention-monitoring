"""Recount previously returned PRM decisions; never runs or refits the7B model."""
import _bootstrap
import pathlib,json,hashlib
P=_bootstrap.ROOT;D=P/'results/prm';manifest=json.loads((D/'MANIFEST.json').read_text())
for n,h in manifest.items():
 if hashlib.sha256((D/n).read_bytes()).hexdigest()!=h:raise ValueError('PRM artifact hash mismatch: '+n)
report=json.loads((D/'comparison.json').read_text());labels={r['key']:r for r in json.loads((P/'results/archived/six_predictions.json').read_text())['routing']};out={}
for point,op in report['operating_points'].items():
 out[point]={}
 for method,decisions in op['per_trajectory_triggers'].items():
  if set(decisions)!=set(labels):raise ValueError('PRM decision coverage mismatch')
  caught=[k for k,r in labels.items() if r['wrong'] and decisions[k] is not None and (method=='full' or decisions[k]<r['end'])]
  neg={r['group'] for r in labels.values() if not r['wrong']};fa={labels[k]['group'] for k,t in decisions.items() if t is not None and not labels[k]['wrong']};metrics=dict(caught=len(caught),wrong=sum(r['wrong'] for r in labels.values()),false_alarm_groups=len(fa),negative_groups=len(neg))
  for field,value in metrics.items():
   if value!=op['test'][method][field]:raise ValueError((point,method,field))
  out[point][method]=metrics
print(json.dumps(dict(passed=True,scope='Archived trigger recount; no new PRM inference or threshold fitting',primary='At5%calibration budget: PRM241/279, fusion238/279; no primary detection gain',operating_points=out),indent=2))
