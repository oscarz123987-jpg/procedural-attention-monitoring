"""Optional engine checks; synthetic training fixtures are not scientific evidence."""
import unittest,importlib.util,pathlib,sys
import numpy as np
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
@unittest.skipUnless(importlib.util.find_spec('torch') is not None,'PyTorch extra not installed')
class TorchTests(unittest.TestCase):
 def test_larger_feature_width_training(self):
  from procedural_monitor.training import fit_pair
  rng=np.random.default_rng(7);rows=[]
  for i in range(4):
   states=rng.normal(size=(6,12)).astype(np.float32)
   from procedural_monitor.hidden_state_probe import rolling
   rows.append(dict(group=str(i),states=states,pool=rolling(states),y=np.array([0,0,0,1,1,1]),indices=np.array([2,4]),attention=rng.normal(size=(2,288)).astype(np.float32),prior=np.zeros((2,17),np.float32)))
  probe,head=fit_pair(rows,7);self.assertEqual(probe['mlp.0.weight'].shape,(64,12));self.assertEqual(head['state.head.weight'].shape,(1,305))
 def test_original_detector_torch_parity(self):
  import subprocess
  result=subprocess.run([sys.executable,str(P/'scripts/check_torch_parity.py')],capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stdout+result.stderr)
