"""Model-aware public facade. Live replay is opt-in and requires genuine weights."""
import json,hashlib
from pathlib import Path
from .routing_detector import FrozenEnsemble,TrainedBundle
from .monitoring import trigger

class Monitor:
    def __init__(self,model_name,checkpoint_path,config_path=None):
        self.model_name=model_name;self.config=json.loads(Path(config_path).read_text()) if config_path else None
        if self.config and self.config['model_name']!=model_name:raise ValueError('Model/config mismatch')
        path=Path(checkpoint_path)
        self.engine=TrainedBundle(path,model_name) if (path/'bundle.json').exists() else FrozenEnsemble(path,model_name)
        if self.config and not (path/'bundle.json').exists():
            for name,value in [('revision','7ae557604adf67be50417f59c2c2f167def9a775'),('attention_layers',[5,11,17]),('hidden_layers',[6,12,18])]:
                if self.config[name]!=value:raise ValueError('Original checkpoint/config '+name+' mismatch')
            if self.config.get('dtype','float32')!='float32':raise ValueError('Original artifacts require the originalfp32 capture protocol')
            if self.config.get('head_indices') is not None:raise ValueError('Original checkpoints require all14heads per selected layer')
        if self.config and (path/'bundle.json').exists():
            meta=self.engine.metadata
            if hashlib.sha256(Path(config_path).read_bytes()).hexdigest()!=meta['config_sha256']:raise ValueError('Trained capture-config fingerprint mismatch')
            if self.config['revision']!=meta['revision']:raise ValueError('Trained revision mismatch')
            expected=(self.config.get('num_hidden_layers',0)*self.config.get('num_attention_heads',0)+17) if meta.get('feature_view')=='lookback' else self.config.get('feature_dimension')
            if expected!=meta['feature_dimension']:raise ValueError('Trained feature schema width mismatch')
    @property
    def members(self):return self.engine.members
    def predict(self,states,attention,prior,indices,lookback=None):return self.engine.predict(states,attention,prior,indices,lookback)
    def evaluate_trajectory(self,*,prompt,generated_text,operations,prefill='',device='cpu',allow_download=False,model_path=None):
        if self.config is None:raise ValueError('Live replay requires explicit pinned config')
        from .model_adapter import AdapterSpec,HFReplayAdapter
        c=self.config;spec=AdapterSpec(c['model_name'],c['revision'],tuple(c['attention_layers']),tuple(c['hidden_layers']),tuple(c['head_indices']) if c.get('head_indices') is not None else None,model_type=c['model_type'],enable_thinking=c.get('enable_thinking',False),dtype=c.get('dtype','float32'))
        adapter=HFReplayAdapter(spec,device,allow_download,model_path);formatted=adapter.format_prompt(prompt,prefill);data=adapter.evaluate(formatted,generated_text,operations)
        view=self.engine.metadata.get('feature_view','routing') if hasattr(self.engine,'metadata') else 'routing'
        attention=data['attention' if view=='routing' else view]
        risks=self.predict(data['states'],attention,data['prior'],data['indices'],data['lookback'] if hasattr(self.engine,'lookback_heads') else None)
        return {'risk':{k:v.tolist() for k,v in risks.items()},'end':data['end'],'status':'Uncalibrated trajectory risks; no alarm assigned. Use a separately bound calibration rule.'}
