"""Development-only prompt-verifying guard. Not an intrinsic routing improvement."""
import sys,re,json,datetime
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(BASE))
import bench_data as bd
from temporal_experiment_data import RUN
from bench_collect import atomic_json
PATTERN=re.compile(r'(?m)^Step\s+(\d+):\s*([+-]?\d+)\s*([+*x\u00d7-])\s*([+-]?\d+)\s*=')
SYMBOL={'add':'+','sub':'-','mul':'*'}
def alerts(problem,prefix):
 out=[]
 for m in PATTERN.finditer(prefix):
  step=int(m.group(1))
  if step<2 or step>len(problem['steps']):continue
  operation=problem['steps'][step-1]
  if operation['kind'] not in SYMBOL:continue
  symbol=m.group(3).replace('x','*').replace('\u00d7','*')
  if symbol!=SYMBOL[operation['kind']] or int(m.group(4))!=operation['arg']:
   out.append({'step':step,'prefix_character_end':m.end(),'symbol':symbol,'operand':int(m.group(4))})
 return out

def main():
 qs=sorted([q for q in bd.load_outputs(RUN,'dev',purpose='development_operation_guard_diagnostic_no_assessment') if q['arm']['arm'] in ('clean','irrelevant')],key=lambda q:q['key']);rows=[]
 for q in qs:
  events=[];seen=set()
  for i,(_,end) in enumerate(q['token_spans']):
   for a in alerts(q['problem'],q['text'][:end]):
    if a['step'] not in seen:events.append({**a,'token':i});seen.add(a['step'])
  wrong=not(q['label']['complete'] and q['label']['final_state_correct']);last=max((i for i,(a,b) in enumerate(q['token_spans']) if b>a),default=-1);onset=(q['token_states']['global'] or {}).get('onset_token')
  first=next((e['token'] for e in events if e['token']<last),None)
  new=next((s for s in q['label']['steps'] if s['cls']=='new_error'),None)
  # Classes vary across archived label schemas; identify first locally new error using actual contract.
  if new is None:new=next((s for s in q['label']['steps'] if s['cls'] in ('new','new_error')),None)
  rows.append({'key':q['key'],'group':q['arm']['group_id'],'wrong':wrong,'complete':q['label']['complete'],'events':events,'precompletion_alert':first is not None,'preonset_alert':first is not None and onset is not None and first<onset,'first_new_step':new['step'] if new else None})
 positives=[r for r in rows if r['wrong']];neg={r['group'] for r in rows if not r['wrong']};fa={r['group'] for r in rows if not r['wrong'] and r['precompletion_alert']};captured=sum(r['precompletion_alert'] for r in positives)
 report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'development_only':True,'exploratory':True,'no_fitting':True,'verifying_prompt_operation_identity':True,'uses_written_result':False,'gold_result_not_used':True,'trajectories':len(rows),'groups':len({r['group'] for r in rows}),'wrong':len(positives),'detected_before_completion':captured,'detected_before_annotated_onset':sum(r['preonset_alert'] for r in positives),'negative_problem_groups':len(neg),'false_alarm_problem_groups':len(fa),'detection':captured/len(positives),'fpr':len(fa)/len(neg),'limits':['Checks prompt instruction identity; not non-verifying internal-state detection','Cannot detect correct-operation arithmetic slips or wrong source input','Prefix numbers must terminate before checking to avoid partial-number alarms','Development-only after prior diagnoses; no fresh confirmation','Before-result warning is not before operation-choice warning']}
 atomic_json(Path(__file__).resolve().parent/'operation_guard_report.json',report);atomic_json(Path(__file__).resolve().parent/'operation_guard_rows.json',rows);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
