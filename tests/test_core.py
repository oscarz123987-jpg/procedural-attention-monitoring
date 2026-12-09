"""Synthetic fixtures below are engineering tests, not research results."""
import unittest,pathlib,sys,json
import numpy as np
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from procedural_monitor.attention_features import channels,extract,prompt_covariates
from procedural_monitor.monitoring import trigger,hybrid_trigger
from procedural_monitor.hidden_state_probe import rolling
from procedural_monitor.operation_checker import alerts
from procedural_monitor.calibration import choose_threshold,assert_disjoint
from procedural_monitor.metrics import summary,paired_group_interval
from procedural_monitor.repair import summarize
from procedural_monitor.model_adapter import AdapterSpec
from procedural_monitor.token_regions import masks,landmarks
from procedural_monitor import load_monitor

class CoreTests(unittest.TestCase):
 def test_feature_values(self):
  a=np.array([[.1,.2,.3,.4]],np.float32);ms=[np.array([0,1,0,0]),np.array([1,0,0,0]),np.array([0,0,1,0]),np.array([1,1,0,0])]
  r,g=channels(a,ms,2,3);np.testing.assert_allclose(r,[[2/3,1/3,.3,.1]],rtol=1e-6);np.testing.assert_allclose(g[:,:2],[[.3,.7]])
 def test_head_order_dimension(self):
  a=np.zeros((1,14,4,4),np.float32)
  for q in range(4):a[:,:,q,:q+1]=1/(q+1)
  layers=[a]*18;ms=[np.array([1,0,0,0]),np.array([0,1,0,0]),np.array([0,0,1,0]),np.array([1,1,0,0])];r,g=extract(layers,ms,2,2,3);self.assertEqual(r.shape,(336,));self.assertEqual(g.shape,(336,));np.testing.assert_array_equal(r.reshape(3,14,8)[0],r.reshape(3,14,8)[1])
 def test_prior_padding(self):
  p=prompt_covariates([{'kind':'add','arg':2},{'kind':'mul','arg':3}],[2]);self.assertEqual(p.shape,(1,17));self.assertTrue((p[:,9:]==0).all())
 def test_alarm_and_completion(self):
  rule={'no_alert':False,'threshold':.5};self.assertEqual(trigger([.6,.6,.6],2,rule),2);self.assertIsNone(trigger([.5,.6,.6],2,rule));self.assertIsNone(trigger([.6,.6,.6],1,rule));self.assertEqual(hybrid_trigger(4,2),2)
 def test_group_calibration(self):
  rows=[{'group':'a','wrong':False,'split':'calibration','end':2}]*2+[{'group':'b','wrong':False,'split':'calibration','end':2}];rule=choose_threshold(rows,[[.2]*3,[.3]*3,[.4]*3],target=0);self.assertEqual(rule['n_negative_groups'],2);self.assertEqual(rule['false_alarm_groups'],0);self.assertEqual(rule['threshold'],.4)
 def test_roles_and_overlap(self):
  with self.assertRaises(ValueError):assert_disjoint(train=['a'],test=['a'])
  with self.assertRaises(ValueError):choose_threshold([{'split':'evaluation'}],[[.2]*3])
 def test_future_state_causality(self):
  a=np.arange(60,dtype=np.float32).reshape(20,3);b=a.copy();b[11:]=10000;np.testing.assert_array_equal(rolling(a)[:11],rolling(b)[:11])
 def test_operation_guard_not_exact(self):
  ops=[{'kind':'add','arg':1},{'kind':'mul','arg':2}];self.assertEqual(len(alerts(ops,'Step 2: 3 + 2 = 5')),1);self.assertEqual(alerts(ops,'Step 2: 999 * 2 = 7'),[]);self.assertEqual(alerts(ops,'Step 2: 3 * 2'),[])
 def test_groups_and_repair_spoils(self):
  rows=[dict(key='a',group='g',wrong=False,trigger=2,early=True,weight=.5),dict(key='b',group='g',wrong=False,trigger=3,early=True,weight=.5),dict(key='c',group='h',wrong=True,trigger=2,early=True,weight=.5)]
  self.assertEqual(summary(rows)['false_alarm_groups'],1);self.assertEqual(paired_group_interval(rows,rows,100),[0.,0.]);self.assertEqual(summarize([dict(original_correct=False,final_correct=True,tokens=2),dict(original_correct=True,final_correct=False,tokens=3)])['net_fixed'],0)
 def test_token_regions_ignore_example_duplicates(self):
  text='Operation 2: subtract 1.\nOperation 2: multiply by 2.\nStep 1: 2 + 1 = 3\n';offsets=[(i,i+1) for i in range(len(text))];current,_,_,_=masks(text,'',offsets,2);self.assertFalse(current[0]);self.assertTrue(current[text.rfind('Operation 2:')])
 def test_no_boundary_on_unfinished_line(self):
  self.assertEqual(landmarks('Step 2: 1 + 2 =',[(i,i+1) for i in range(14)]),[])
 def test_dynamic_larger_qwen_dimensions(self):
  class Config:model_type='qwen2';num_hidden_layers=28;num_attention_heads=12
  spec=AdapterSpec('Qwen/Qwen2.5-1.5B-Instruct','resolved-commit',(6,13,20),(7,14,21));self.assertEqual(spec.feature_dimension(Config()),305)
  with self.assertRaises(ValueError):AdapterSpec('x','main',(6,),(7,)).validate(Config())
 def test_original_weights_reject_bigger_model(self):
  with self.assertRaises(ValueError):load_monitor(model_name='Qwen/Qwen2.5-7B-Instruct',checkpoint_path=P/'artifacts')
 def test_genuine_ensemble_causal_and_deterministic(self):
  m=load_monitor(checkpoint_path=P/'artifacts')
  with np.load(P/'examples/archived_development_features.npz') as z:x={k:z[k] for k in z.files}
  a=m.predict(x['states'],x['attention'],x['prior'],x['indices']);b=m.predict(x['states'],x['attention'],x['prior'],x['indices']);np.testing.assert_array_equal(a['routing'],b['routing']);self.assertEqual(len(m.members),15)
  states=x['states'].copy();states[25:]=1000;c=m.predict(states,x['attention'],x['prior'],x['indices']);np.testing.assert_array_equal(a['routing'][:25],c['routing'][:25])

if __name__=='__main__':unittest.main()
