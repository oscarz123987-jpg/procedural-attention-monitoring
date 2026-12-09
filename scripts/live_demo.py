"""Live LM feature replay and optional edited continuation. No warning is hard-coded."""
import _bootstrap
import argparse,hashlib,json,time,pathlib,sys
import numpy as np
from procedural_monitor import load_monitor
from procedural_monitor.monitoring import trigger
from procedural_monitor.operation_checker import first_trigger

def check_examples(root):
 p=root/'examples/colab_demo'
 for n,h in json.loads((p/'MANIFEST.json').read_text()).items():
  if hashlib.sha256((p/n).read_bytes()).hexdigest()!=h:raise ValueError('Demo artifact hash mismatch '+n)
 return p

def run(root,output,live=True,edited=None):
 root=pathlib.Path(root);output=pathlib.Path(output);output.mkdir(parents=True,exist_ok=True);P=check_examples(root);rules=json.loads((P/'reference_rule.json').read_text());model=load_monitor(checkpoint_path=root/'artifacts',config_path=root/'configs/qwen2_5_0_5b.yaml');start=time.monotonic();adapter=None
 if live:
  import torch
  if not torch.cuda.is_available():raise RuntimeError('Live demo needs a GPU runtime. The separate CPU notebook works without it.')
  from procedural_monitor.model_adapter import AdapterSpec,HFReplayAdapter
  adapter=HFReplayAdapter(AdapterSpec(rules['model_name'],rules['revision'],(5,11,17),(6,12,18)),device='cuda',allow_download=True)
 records=[]
 for name in (['edited'] if edited is not None else ['known_error','correct']):
  example=json.loads((P/('correct.json' if name=='edited' else name+'.json')).read_text());text=edited if name=='edited' else example['generated_text'];t0=time.monotonic()
  if adapter is not None:
   prompt=adapter.tokenizer.decode(example['prompt_token_ids'],skip_special_tokens=False)
   if name=='edited':data=adapter.evaluate(prompt,text,example['operations'])
   else:data=adapter.evaluate_tokenized(prompt,text,example['operations'],example['prompt_token_ids']+example['generated_token_ids'],len(example['prompt_token_ids']),example['token_spans'])
  else:
   if edited is not None:raise ValueError('Edited text requires fresh live feature extraction; no cached substitution')
   with np.load(P/(name+'.npz'),allow_pickle=False) as z:data={k:z[k] for k in z.files}
   data.update(token_spans=example['token_spans'],end=example['end'])
  risks=model.predict(data['states'],data['attention'],data['prior'],data['indices'])['routing'];alarm=trigger(risks,int(data['end']),rules['rule']);checker=first_trigger(example['operations'],text,data['token_spans'],int(data['end']))
  record=dict(name=name,key=example['key'] if name!='edited' else 'interactive_edit',mode='live pinned-model feature replay' if live else 'cached detector replay',generated_text=text,assistant_prefill=example['assistant_prefill'],user_prompt=example['user_prompt'],risk=risks.tolist(),token_spans=data['token_spans'],last_content_token=int(data['end']),first_alert=alarm,alert_before_completion=alarm is not None and alarm<int(data['end']),checker_first_alert=checker,checker_alert_before_completion=checker is not None and checker<int(data['end']),reference_threshold=rules['rule']['threshold'],example_seconds=time.monotonic()-t0,reference_label_wrong=example['reference_label_wrong'] if name!='edited' else None,reference_routing_trigger=example['reference_routing_trigger'] if name!='edited' else None,calibration_status='Historical six-step reference threshold; edits are exploratory, no new FPR guarantee')
  if name!='edited':
   with np.load(P/(name+'.npz'),allow_pickle=False) as z:cached=model.predict(z['states'],z['attention'],z['prior'],z['indices'])['routing']
   record['max_cached_risk_difference']=float(np.max(abs(risks-cached))) if risks.shape==cached.shape else None;record['archived_alert_matches']=alarm==example['reference_routing_trigger']
  records.append(record);(output/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
 from datetime import datetime,timezone
 receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),live_model_executed=live,seconds_including_model_loading=time.monotonic()-start,selected_demonstrations_not_evaluation=True,records=records)
 (output/'report.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

def show_report(report):
 """Notebook renderer: exact trace, actual alerts, checker and score timeline."""
 from IPython.display import display,HTML
 import html
 import matplotlib.pyplot as plt
 for r in report['records']:
  early=r['alert_before_completion'];title=r['name'].replace('_',' ').title();message='Alert before completion' if early else 'Alert at completion' if r['first_alert'] is not None else 'No routing alert'
  display(HTML('<h3>'+html.escape(title)+'</h3><p><b>'+html.escape(message)+'</b> · First alert: '+html.escape(str(r['first_alert']))+' · Checker alert: '+html.escape(str(r['checker_first_alert']))+'</p><pre>'+html.escape(r['assistant_prefill']+r['generated_text'])+'</pre>'))
  fig,ax=plt.subplots(figsize=(10,3));ax.plot(r['risk'],label='Original learned monitor');ax.axhline(r['reference_threshold'],linestyle='--',color='gray',label='Frozen reference threshold')
  if r['first_alert'] is not None:ax.axvline(r['first_alert'],color='#c94040',label='First routing alert')
  if r['checker_first_alert'] is not None:ax.axvline(r['checker_first_alert'],color='#c58020',linestyle=':',label='Checker alert')
  ax.axvline(r['last_content_token'],color='black',linestyle=':',label='Completion index');ax.set(xlabel='Original predictor-token position',ylabel='Error risk',ylim=(0,1.03));ax.legend(loc='best',fontsize=8);fig.tight_layout();display(fig);plt.close(fig)
  print(r['mode']);print(r['calibration_status'])
  if 'archived_alert_matches' in r:print('Archived alert matches:',r['archived_alert_matches'],'; max cached risk difference:',r['max_cached_risk_difference'])
 print('Measured seconds including model loading:',round(report['seconds_including_model_loading'],2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--cached',action='store_true');p.add_argument('--edited-file');a=p.parse_args()
 sys.path.insert(0,str(pathlib.Path(a.root)/'src'));run(a.root,a.output,not a.cached,pathlib.Path(a.edited_file).read_text() if a.edited_file else None)
