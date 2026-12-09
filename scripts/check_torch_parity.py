"""Optional numeric parity on genuine cached tensors; no base-model download."""
import _bootstrap
import json
import numpy as np
try:import torch
except ImportError:raise SystemExit('PyTorch is required for this separate optional parity check. Install the live extra; no LM weights needed.')
from procedural_monitor import load_monitor
from procedural_monitor.hidden_state_probe import rolling
P=_bootstrap.ROOT;model=load_monitor(checkpoint_path=P/'artifacts')
with np.load(P/'examples/archived_development_features.npz',allow_pickle=False) as z:x={k:z[k] for k in z.files}
reference=np.zeros(len(x['states']),np.float64);pool=torch.from_numpy(rolling(x['states']));features=np.concatenate([x['attention'],x['prior']],1);torch.set_num_threads(2)
for probe,head in model.members:
 w=probe.w;r=head.w
 with torch.inference_mode():
  h=torch.relu(torch.nn.functional.linear(pool,torch.from_numpy(w['mlp.0.weight']),torch.from_numpy(w['mlp.0.bias'])));y=torch.nn.functional.linear(h,torch.from_numpy(w['mlp.2.weight']),torch.from_numpy(w['mlp.2.bias']));base=y[:,1]-y[:,0]
  standardized=torch.from_numpy((features-r['mean'])/r['scale']);values=torch.nn.functional.linear(standardized,torch.from_numpy(r['state.head.weight']),torch.from_numpy(r['state.head.bias'])).numpy().ravel();delta=np.zeros(len(base),np.float32)
  for index,v in zip(x['indices'],values):delta[index:]=v
  reference+=torch.sigmoid(base+torch.from_numpy(delta)).numpy()/len(model.members)
actual=model.predict(x['states'],x['attention'],x['prior'],x['indices'])['routing'];error=float(np.max(abs(actual-reference)))
if error>2e-5:raise AssertionError('Numeric parity failed: '+str(error))
print(json.dumps(dict(passed=True,max_absolute_risk_difference=error,tolerance=2e-5,scope='Torch-vs-NumPy detector arithmetic on genuine cached features; not live feature replay'),indent=2))
