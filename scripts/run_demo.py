"""Genuine frozen ensemble replay on one archived development trajectory by default."""
import _bootstrap
import argparse,json
import numpy as np
from procedural_monitor import load_monitor
from procedural_monitor.operation_checker import first_trigger
p=argparse.ArgumentParser();p.add_argument('--config',default=str(_bootstrap.ROOT/'configs/qwen2_5_0_5b.yaml'));p.add_argument('--live',action='store_true');p.add_argument('--allow-download',action='store_true');p.add_argument('--device',default='cpu');p.add_argument('--model-path');p.add_argument('--artifacts',default=str(_bootstrap.ROOT/'artifacts'));args=p.parse_args()
config=json.load(open(args.config));example=json.loads((_bootstrap.ROOT/'examples/archived_development_trace.json').read_text())
if args.live:
 from procedural_monitor.model_adapter import AdapterSpec,HFReplayAdapter
 spec=AdapterSpec(config['model_name'],config['revision'],tuple(config['attention_layers']),tuple(config['hidden_layers']),tuple(config['head_indices']) if config.get('head_indices') is not None else None,model_type=config['model_type'],enable_thinking=config.get('enable_thinking',False),dtype=config.get('dtype','float32'))
 adapter=HFReplayAdapter(spec,args.device,args.allow_download,args.model_path);formatted=adapter.format_prompt(example['prompt'],example['prefill']);data=adapter.evaluate(formatted,example['generated_text'],example['operations'])
else:
 if config['model_name']!='Qwen/Qwen2.5-0.5B-Instruct':raise ValueError('Packaged cached trace belongs only to original0.5B model; capture a target-model trace and retrain first')
 with np.load(_bootstrap.ROOT/'examples/archived_development_features.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
if args.live and config['model_name']=='Qwen/Qwen2.5-0.5B-Instruct':
 with np.load(_bootstrap.ROOT/'examples/archived_development_features.npz',allow_pickle=False) as z:
  for field in ['states','attention','prior','indices']:
   np.testing.assert_allclose(data[field],z[field],rtol=2e-4,atol=3e-5,err_msg='Live/cached feature parity failed: '+field)
monitor=load_monitor(model_name=config['model_name'],checkpoint_path=args.artifacts,config_path=args.config);view=monitor.engine.metadata.get('feature_view','routing') if hasattr(monitor.engine,'metadata') else 'routing'
risk=monitor.predict(data['states'],data['attention' if view=='routing' else view],data['prior'],data['indices'],data.get('lookback') if hasattr(monitor.engine,'lookback_heads') else None)
primary=risk.get('corrected',risk.get('routing'))
print(json.dumps(dict(feature_view=view,mode='live feature replay' if args.live else 'archived development feature replay',genuine_original_checkpoint_pairs=len(monitor.members),scope='Demonstration on exposed development data; not evaluation',tokens=len(risk['routing']),max_corrected_risk=float(max(primary)),max_probe_risk=float(max(risk['baseline'])),max_adapted_lookback_risk=float(max(risk['lookback'])) if 'lookback' in risk else None,operation_guard_trigger=first_trigger(example['operations'],example['generated_text'],example['token_spans'],example['end']),routing_alarm='Not assigned: calibration must match the application setting',risk_timeline=primary.tolist()),indent=2))
