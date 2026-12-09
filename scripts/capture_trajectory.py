"""Explicit replay: development by default; later partitions require saved freezes."""
import _bootstrap
import argparse,json,pathlib,hashlib
import numpy as np
from procedural_monitor.model_adapter import AdapterSpec,HFReplayAdapter
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--allow-download',action='store_true');p.add_argument('--model-path');p.add_argument('--role',choices=['development','calibration','evaluation'],default='development');p.add_argument('--frozen-bundle');p.add_argument('--thresholds');a=p.parse_args();out=pathlib.Path(a.output)
if out.suffix!='.npz':raise ValueError('Output must have.npz extension')
if out.exists():raise FileExistsError('Preserve existing capture')
cfg=json.load(open(a.config));q=json.load(open(a.input))
if q['role']!=a.role:raise ValueError('Input and explicitly admitted capture roles differ')
if a.role!='development':
 if not a.frozen_bundle:raise ValueError('Non-development capture requires a frozen trained bundle')
 bundle=pathlib.Path(a.frozen_bundle)/'bundle.json';meta=json.loads(bundle.read_text())
 if q['group'] in meta['all_development_groups'] or cfg['model_name']!=meta['model_name'] or cfg['revision']!=meta['revision']:raise ValueError('Model identity or development-group exclusion failed')
 if a.role=='evaluation':
  if not a.thresholds:raise ValueError('Evaluation capture requires previously frozen thresholds')
  rule=json.load(open(a.thresholds))
  if rule['bundle_sha256']!=hashlib.sha256(bundle.read_bytes()).hexdigest() or q['group'] in rule['calibration_groups']:raise ValueError('Threshold freeze or calibration-group exclusion failed')
spec=AdapterSpec(cfg['model_name'],cfg['revision'],tuple(cfg['attention_layers']),tuple(cfg['hidden_layers']),tuple(cfg['head_indices']) if cfg.get('head_indices') is not None else None,model_type=cfg['model_type'],enable_thinking=cfg.get('enable_thinking',False),dtype=cfg.get('dtype','float32'))
adapter=HFReplayAdapter(spec,a.device,a.allow_download,a.model_path);data=adapter.evaluate(q['prompt'],q['generated_text'],q['operations']);arrays={k:v for k,v in data.items() if isinstance(v,np.ndarray)}
if 'y' in q:
 y=np.asarray(q['y'],np.int64)
 if y.shape!=(len(data['states']),) or not set(np.unique(y))<={0,1}:raise ValueError('Binary token targets must match target tokenizer')
 arrays['y']=y
arrays['config_sha256']=np.asarray(hashlib.sha256(pathlib.Path(a.config).read_bytes()).hexdigest())
np.savez_compressed(out,**arrays);out.with_suffix('.json').write_text(json.dumps(dict(model_name=cfg['model_name'],revision=cfg['revision'],role=a.role,config_sha256=str(arrays['config_sha256']),key=q['key'],group=q['group'],token_spans=data['token_spans'],end=data['end'],feature_dimension=arrays['attention'].shape[1]+17,sha256=hashlib.sha256(out.read_bytes()).hexdigest()),indent=2)+'\n')
