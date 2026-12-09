"""Recount existing recorded predictions; no inference or reserved-data access."""
import _bootstrap
import argparse,json,hashlib
from procedural_monitor.metrics import summary,weighted_auroc,original_paired_interval
from procedural_monitor.repair import summarize
P=_bootstrap.ROOT
p=argparse.ArgumentParser();p.add_argument('--study',choices=['six_step','eight_step','repair','all'],default='all');args=p.parse_args();E=P/'results/archived';manifest=json.loads((E/'MANIFEST.json').read_text())
for name,m in manifest.items():
 if hashlib.sha256((E/name).read_bytes()).hexdigest()!=m['sha256']:raise ValueError('Archived evidence changed: '+name)
result={};reference=json.loads((E/'prediction_reproduction.json').read_text())
for name,key,filename in [('six_step','six','six_predictions.json'),('eight_step','eight','eight_predictions.json')]:
 if args.study not in [name,'all']:continue
 data=json.loads((E/filename).read_text());data=data['p1'] if name=='eight_step' else data;result[name]={}
 for method,rows in data.items():
  value=summary(rows);ref=reference['results'][key]['methods'][method]
  for field in ['caught','incorrect_trajectories','negative_groups','false_alarm_groups','detection']:
   if value[field]!=ref[field]:raise ValueError((method,field,value[field],ref[field]))
  value['auroc']=weighted_auroc(rows)
  if abs(value['auroc']-ref['auroc'])>1e-12:raise ValueError('AUROC mismatch')
  result[name][method]=value
 result[name]['paired_intervals']=({
  'routing_plus_guard_minus_guard':original_paired_interval(data['routing+guard'],data['guard'])
 } if name=='six_step' else {'routing_minus_lookback':original_paired_interval(data['routing'],data['lookback'])})
if args.study in ['repair','all']:
 plan=json.loads((E/'temporal_repair_plan.json').read_text());bank=json.loads((E/'temporal_repairs.json').read_text());audit=json.loads((E/'repair_budget_audit.json').read_text());result['repair']=[]
 for ref in audit['call_budget_rows']:
  rows=[bank[k+'::step'+str(s)] for k,s in plan['policies'][ref['policy']][:ref['budget']]];value=summarize(rows)
  for field in value:
   if value[field]!=ref[field]:raise ValueError((ref['policy'],field))
  result['repair'].append(dict(policy=ref['policy'],budget=ref['budget'],**value))
print(json.dumps(dict(passed=True,scope='Endpoint reproduction from original recorded predictions, not live inference',results=result),indent=2))
