"""Maintainer-only export from previously reported study outputs; no inference."""
import pathlib,json,hashlib,sys
import numpy as np
R=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'src'))
from procedural_monitor import load_monitor
from procedural_monitor.attention_features import prompt_covariates
from procedural_monitor.monitoring import trigger
from procedural_monitor.operation_checker import first_trigger
project=R.parent;B=project/'detector_integration/multistep/bench_runs/length6_fresh';rows=json.loads((R/'results/archived/six_predictions.json').read_text())['routing'];raw={r['key']:r for r in [json.loads(s) for s in (project/'output/prm_comparison_handoff_2026_12_06/SIX_STEP_EVALUATION_INPUTS.jsonl').read_text().splitlines()]};rulepath=B/'length_transfer_study/thresholds.json';rule=json.loads(rulepath.read_text())['routing'];model=load_monitor(checkpoint_path=R/'artifacts');out=R/'examples/colab_demo'
choices={'known_error':min((r for r in rows if r['wrong'] and r['early'] and r['complete']),key=lambda r:(r['n'],-r['score'],r['key'])),'correct':min((r for r in rows if not r['wrong'] and r['trigger'] is None and r['complete']),key=lambda r:(r['score'],r['key']))}
manifest=[]
for name,r in choices.items():
 q=raw[r['key']]
 with np.load(B/'outputs/sealed'/(r['key']+'.npz'),allow_pickle=False) as z:states=z['states'].astype(np.float32).reshape(r['n'],-1)
 with np.load(B/'study_capture'/(r['key']+'.npz'),allow_pickle=False) as z:attention=z['routing'].astype(np.float32);lookback=z['lookback'].astype(np.float32);indices=z['indices'].astype(np.int64);steps=z['steps'] if 'steps' in z else None
 if steps is None:
  from procedural_monitor.token_regions import landmarks
  steps=[lm['step'] for lm in landmarks(q['generated_text'],q['original_generated_token_spans'])]
 prior=prompt_covariates(q['source_operations'],steps);risk=model.predict(states,attention,prior,indices)['routing'];alarm=trigger(risk,r['end'],rule)
 assert alarm==r['trigger'],(name,alarm,r['trigger'])
 record=dict(name=name,key=r['key'],role='previously_evaluated_demonstration',user_prompt=q['user_prompt'],assistant_prefill=q['assistant_prefill'],generated_text=q['generated_text'],operations=q['source_operations'],prompt_token_ids=q['original_prompt_token_ids'],generated_token_ids=q['original_generated_token_ids'],token_spans=q['original_generated_token_spans'],end=r['end'],reference_label_wrong=r['wrong'],reference_routing_trigger=r['trigger'],reference_routing_early=r['early'],source_output_sha256=q['source_output_sha256'],selection='Selected demonstration, not representative evaluation')
 (out/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n');np.savez_compressed(out/(name+'.npz'),states=states,attention=attention,lookback=lookback,prior=prior,indices=indices)
 manifest.append(dict(name=name,key=r['key'],cached_trigger=alarm,early=alarm is not None and alarm<r['end'],checker_trigger=first_trigger(record['operations'],record['generated_text'],record['token_spans'],record['end'])))
(out/'reference_rule.json').write_text(json.dumps(dict(model_name='Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',scope='Original six-step equation_cmp_example setting',source_sha256=hashlib.sha256(rulepath.read_bytes()).hexdigest(),rule=rule,edited_examples='Exploratory use of reference threshold; no claimed calibrated FPR'),indent=2)+'\n')
(out/'MANIFEST.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.json'},indent=2)+'\n')
print(json.dumps(manifest,indent=2))
