"""Genuine standardized residual heads; ensemble probabilities, not averaged logits."""
import json,hashlib
from pathlib import Path
import numpy as np
from .hidden_state_probe import HiddenStateProbe

def sigmoid(x):
    x=np.asarray(x);out=np.empty_like(x);positive=x>=0;out[positive]=1/(1+np.exp(-x[positive]));e=np.exp(x[~positive]);out[~positive]=e/(1+e);return out

class RoutingCorrection:
    def __init__(self,weights,expected_dimension=353):
        self.w=weights
        if weights['mean'].shape!=(expected_dimension,) or weights['scale'].shape!=(expected_dimension,):raise ValueError('Incompatible feature checkpoint')
        if weights['state.head.weight'].shape!=(1,expected_dimension):raise ValueError('Invalid routing head')
    def values(self,attention,prior):
        x=np.concatenate([np.asarray(attention,np.float32),np.asarray(prior,np.float32)],axis=1)
        if x.shape[1]!=len(self.w['mean']) or not np.isfinite(x).all():raise ValueError('Feature width does not match trained checkpoint')
        w=self.w;return (((x-w['mean'])/w['scale'])@w['state.head.weight'].T+w['state.head.bias']).ravel()

class FrozenEnsemble:
    def __init__(self,artifact_directory,model_name='Qwen/Qwen2.5-0.5B-Instruct'):
        if model_name!='Qwen/Qwen2.5-0.5B-Instruct':raise ValueError('Original weights are model-specific; train a new target-model bundle')
        path=Path(artifact_directory);manifest=json.loads((path/'MANIFEST.json').read_text());known={Path(m['export']).name:m for m in manifest};self.members=[];self.lookback_heads=[]
        def load(name):
            if name not in known:raise FileNotFoundError('Missing archived checkpoint '+name)
            p=path/name
            if hashlib.sha256(p.read_bytes()).hexdigest()!=known[name]['export_sha256']:raise ValueError('Checkpoint hash mismatch '+name)
            with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
        for seed in [7,42,137]:
            for fold in range(5):
                self.members.append((HiddenStateProbe(load(f'probe_s{seed}_f{fold}.npz')),RoutingCorrection(load(f'routing_s{seed}_f{fold}.npz'))))
                self.lookback_heads.append(RoutingCorrection(load(f'lookback_s{seed}_f{fold}.npz')))
    def predict(self,states,attention,prior,indices,lookback=None):
        states=np.asarray(states,np.float32);n=len(states);indices=np.asarray(indices,int)
        if len(indices)!=len(attention) or len(indices)!=len(prior) or np.any(indices<0) or np.any(indices>=n) or np.any(np.diff(indices)<=0):raise ValueError('Invalid causal landmark alignment')
        baseline=np.zeros(n,np.float64);routing=np.zeros(n,np.float64);lookback_risk=np.zeros(n,np.float64)
        if lookback is not None and not hasattr(self,'lookback_heads'):raise ValueError('Pass target-model comparator features to its own trained bundle')
        for j,(probe,head) in enumerate(self.members):
            base=probe.logits(states);delta=np.zeros(n,np.float32)
            for index,value in zip(indices,head.values(attention,prior)):delta[index:]=value
            baseline+=sigmoid(base);routing+=sigmoid(base+delta)
            if lookback is not None:
                extra=np.zeros(n,np.float32)
                for index,value in zip(indices,self.lookback_heads[j].values(lookback,prior)):extra[index:]=value
                lookback_risk+=sigmoid(base+extra)
        result={'baseline':baseline/len(self.members),'routing':routing/len(self.members)}
        if lookback is not None:result['lookback']=lookback_risk/len(self.members)
        return result

class TrainedBundle(FrozenEnsemble):
    """Target-model-specific trained bank, never substitutes original Qwen0.5B weights."""
    def __init__(self,directory,model_name):
        path=Path(directory);meta=json.loads((path/'bundle.json').read_text())
        if meta['model_name']!=model_name:raise ValueError('Model/checkpoint identity mismatch')
        self.metadata=meta;self.members=[]
        for member in meta['members']:
            arrays=[]
            for kind in ['probe','routing']:
                name=member[kind];file=path/name
                if hashlib.sha256(file.read_bytes()).hexdigest()!=meta['sha256'][name]:raise ValueError('Checkpoint hash mismatch')
                with np.load(file,allow_pickle=False) as z:arrays.append({k:z[k] for k in z.files})
            self.members.append((HiddenStateProbe(arrays[0]),RoutingCorrection(arrays[1],meta['feature_dimension'])))
        if not self.members:raise ValueError('Empty trained bank')

    def predict(self,states,attention,prior,indices,lookback=None):
        values=super().predict(states,attention,prior,indices,lookback)
        values['corrected']=values.pop('routing')
        values[self.metadata.get('feature_view','routing')]=values['corrected']
        return values
