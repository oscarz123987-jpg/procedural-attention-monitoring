"""Synthetic engineering fixtures only. No LLM jobs, trained research labels or test outputs."""
import pathlib,sys,unittest,json,tempfile,hashlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'src' if (HERE/'src').exists() else HERE.parents[1]/'src'),str(HERE)]
from study_core import source_items,source_risks,window_features,cheap_features,bootstrap_contrast
from procedural_monitor.training import load_records
from procedural_monitor.calibration import choose_threshold

class StudyTests(unittest.TestCase):
 def test_pairing_and_source_signatures(self):
  a=source_items('development',8,3);b=source_items('calibration',8,3)
  self.assertEqual(len(a),6);self.assertEqual(len({q['signature'] for q in a}),3);self.assertFalse({q['signature'] for q in a}&{q['signature'] for q in b});self.assertTrue(all(q['arm']['supplied_s1']==q['problem']['truth'][0] for q in a))
 def test_prefix_source_control_causality(self):
  p={'start':1,'steps':[{'kind':'add','arg':1},{'kind':'mul','arg':2}]};text='Step 2: 2 + 2 = 4\n';spans=[(i,i+1) for i in range(len(text))];op,num=source_risks(p,text,spans);changed=text[:12]+'9'*6
  other,_=source_risks(p,changed,spans);np.testing.assert_array_equal(op[:12],other[:12]);self.assertTrue(op[-1]);self.assertFalse(num.any())
 def test_no_partial_result_false_alarm(self):
  p={'start':8,'steps':[{'kind':'add','arg':1},{'kind':'mul','arg':2}]};text='Step 2: 9 * 2 = 18\n';spans=[(i,i+1) for i in range(len(text))];_,numeric=source_risks(p,text,spans);self.assertFalse(numeric.any())
 def test_native_label_polarity(self):
  x=np.ones((12,3),np.float32);y=np.array([0]*9+[1]*3);v,target=window_features(x,y);self.assertEqual(target.tolist(),[0,0,1,1,1]);np.testing.assert_array_equal(v,np.ones((5,3)))
 def test_native_window_causality(self):
  a=np.arange(60,dtype=np.float32).reshape(20,3);b=a.copy();b[12:]=999;np.testing.assert_array_equal(window_features(a)[0][:5],window_features(b)[0][:5])
 def test_cheap_features_do_not_use_final_length(self):
  s=[(i,i+1) for i in range(12)];a=cheap_features(np.ones((12,3)), 'Step 2: 1+2',s,100,8);b=cheap_features(np.ones((12,3)), 'Step 2: 1+2 extra future',s,100,8);np.testing.assert_array_equal(a,b)
 def test_negative_only_group_calibration(self):
  records=[{'split':'calibration','wrong':False,'group':'a','end':3},{'split':'calibration','wrong':True,'group':'b','end':3}];a=choose_threshold(records,[[.2]*4,[.9]*4]);b=choose_threshold(records,[[.2]*4,[0.]*4]);self.assertEqual(a,b)
 def test_pair_bootstrap_zero(self):
  rows=[dict(key='a',group='x',wrong=True,weight=.5,early=True,trigger=2),dict(key='b',group='x',wrong=False,weight=.5,early=False,trigger=None)];v=bootstrap_contrast(rows,rows,draws=100,family=54);self.assertEqual(v['catch_difference_ci95'],[0.,0.]);self.assertEqual(v['fpr_difference_ci95'],[0.,0.])
 def test_training_memory_and_split_contract(self):
  with tempfile.TemporaryDirectory() as td:
   p=pathlib.Path(td);config='a'*64;np.savez_compressed(p/'x.npz',states=np.ones((4,12),np.float16),attention=np.ones((1,288),np.float32),prior=np.zeros((1,17),np.float32),indices=np.array([2]),y=np.array([0,0,1,1]),config_sha256=np.asarray(config));m=dict(revision='resolved',config_sha256=config,records=[dict(key='x',group='g',role='development',path='x.npz',sha256=hashlib.sha256((p/'x.npz').read_bytes()).hexdigest())]);(p/'m.json').write_text(json.dumps(m));_,rows=load_records(p/'m.json');self.assertNotIn('states',rows[0]);self.assertEqual(rows[0]['pool'].shape,(4,12));m['records'][0]['role']='evaluation';(p/'m.json').write_text(json.dumps(m))
   with self.assertRaises(ValueError):load_records(p/'m.json')
if __name__=='__main__':unittest.main()
