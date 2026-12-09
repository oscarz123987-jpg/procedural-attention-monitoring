"""Small synthetic Torch checks before any base-model download. Not research evidence."""
import sys,pathlib,json,os
os.environ.update(USE_TF="0",TRANSFORMERS_NO_TF="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from procedural_monitor.training import fit_pair
from procedural_monitor.hidden_state_probe import rolling,HiddenStateProbe
from procedural_monitor.routing_detector import RoutingCorrection
rng=np.random.default_rng(7);rows=[]
for i in range(4):
 states=rng.normal(size=(24,12)).astype(np.float32);rows.append(dict(group=str(i),pool=rolling(states),y=np.array([0]*16+[1]*8),indices=np.array([8,17,21]),attention=rng.normal(size=(3,288)).astype(np.float32),prior=np.zeros((3,17),np.float32)))
probe,head=fit_pair(rows,7)
for r in rows:r['attention']=rng.normal(size=(3,96)).astype(np.float32)
probe2,head2=fit_pair(rows,7,probe_weights=probe)
assert all(np.array_equal(probe[k],probe2[k]) for k in probe),'Comparator did not preserve shared probe'
assert head['state.head.weight'].shape==(1,305) and head2['state.head.weight'].shape==(1,113)
x=rng.normal(size=(12,12)).astype(np.float32);pool=torch.from_numpy(rolling(x));w=probe
with torch.inference_mode():
 h=torch.relu(torch.nn.functional.linear(pool,torch.from_numpy(w['mlp.0.weight']),torch.from_numpy(w['mlp.0.bias'])));y=torch.nn.functional.linear(h,torch.from_numpy(w['mlp.2.weight']),torch.from_numpy(w['mlp.2.bias']));expected=(y[:,1]-y[:,0]).numpy()
np.testing.assert_allclose(HiddenStateProbe(probe).logits(x),expected,rtol=2e-5,atol=2e-5)
(ROOT/'ENGINEERING_PREFLIGHT.json').write_text(json.dumps(dict(passed=True,synthetic_only=True,shared_probe_exact=True,dynamic_feature_widths=[305,113],numpy_torch_probe_parity=True,new_LM_calls=0),indent=2)+'\n');print('Synthetic engineering preflight passed; no research model has run yet.')
# Exercise real Qwen2 eager attention and the new capture path on a tiny random
# synthetic architecture before downloading any pretrained model weights.
from transformers import Qwen2Config,Qwen2ForCausalLM
from procedural_monitor.model_adapter import AdapterSpec,HFReplayAdapter
cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)
cfg._attn_implementation='eager'
class CharacterTokenizer:
 def __call__(self,text,**kwargs):return {'input_ids':[i%61+1 for i in range(len(text))],'offset_mapping':[(i,i+1) for i in range(len(text))]}
adapter=HFReplayAdapter.__new__(HFReplayAdapter);adapter.torch=torch;adapter.device='cuda';adapter.config=cfg;adapter.spec=AdapterSpec('synthetic','synthetic',(0,1,2),(1,2,3),dtype='float16');adapter.tokenizer=CharacterTokenizer();adapter.model=Qwen2ForCausalLM(cfg).to('cuda',dtype=torch.float16).eval()
prompt='Operation 1: add 1.\nOperation 2: multiply by 2.\nOperation 3: add 1.\nStep 1: 1 + 1 = 2\n';text='Step 2: 2 * 2 = 4\nStep 3: 4 + 1 = 5\n';spans=[(i,i+1) for i in range(len(text))];allids=adapter.tokenizer(prompt+text)['input_ids'];ops=[{'kind':'add','arg':1},{'kind':'mul','arg':2},{'kind':'add','arg':1}]
data=adapter.evaluate_tokenized(prompt,text,ops,allids,len(prompt),spans,include_token_controls=True)
assert data['attention'].shape==(1,96) and data['native_lookback'].shape==(len(text),16) and data['cheap'].shape==(len(text),3)
changed=allids.copy();changed[len(prompt)+10:]=[2]*len(changed[len(prompt)+10:]);other=adapter.evaluate_tokenized(prompt,text,ops,changed,len(prompt),spans,include_token_controls=True)
for name in ['states','native_lookback','cheap']:np.testing.assert_allclose(data[name][:10],other[name][:10],rtol=2e-3,atol=2e-3)
for name in ['states','attention','generic','lookback','native_lookback','cheap']:assert np.isfinite(data[name]).all()
result=json.loads((ROOT/'ENGINEERING_PREFLIGHT.json').read_text());result.update(tiny_random_Qwen2_gpu_capture=True,causal_prefix_capture_check=True,pretrained_model_forwards=0,synthetic_Qwen2_forwards=2);result.pop('new_LM_calls',None);(ROOT/'ENGINEERING_PREFLIGHT.json').write_text(json.dumps(result,indent=2)+'\n');print('Tiny synthetic Qwen2 GPU replay and prefix-causality checks passed.')
