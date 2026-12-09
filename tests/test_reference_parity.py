"""Original implementation comparison on labeled synthetic geometry, not evidence."""
import ast,json,pathlib,re,sys,types,unittest
import numpy as np
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from procedural_monitor.attention_features import extract
from procedural_monitor.token_regions import masks,landmarks

class Tensor(np.ndarray):
 def float(self):return self
 def numpy(self):return np.asarray(self)

class OriginalParityTests(unittest.TestCase):
 def test_all48_original_development_boundaries(self):
  fixtures=json.loads((P/'tests/development_boundary_fixtures.json').read_text())
  for r in fixtures:self.assertEqual([s['index'] for s in landmarks(r['text'],r['token_spans'])],r['expected_indices'])
 def test_original_feature_function(self):
  tree=ast.parse((P/'reference/midline_routing_dev.py').read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='routing_features');namespace={'np':np,'re':re};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<original-function>','exec'),namespace)
  prompt='Operation 1: add 1.\nOperation 2: multiply by 2.\nOperation 3: subtract 3.\nStep 1: 1 + 1 = 2\n';text='Step 2: 2 * 2 = 4\nStep 3: 4 - 3 = 1\n';spans=[(i,i+1) for i in range(len(text))];combined=[(i,i+1) for i in range(len(prompt)+len(text))];steps=[]
  for k in [2,3]:
   m=re.search(r'Step '+str(k)+r':[^\n]*= (\d+)',text);steps.append({'step':k,'span':[m.start(1),m.end(1)]})
  lms=[{'step':2,'index':text.index('\n')+1}];n=len(combined);a=np.zeros((1,14,n,n),np.float32).view(Tensor)
  for q in range(n):a[:,:,q,:q+1]=np.arange(1,q+2)/np.arange(1,q+2).sum()
  result=types.SimpleNamespace(attentions=[a]*18);r={'problem':{'steps':[{}, {}, {}]},'label':{'steps':steps},'token_spans':spans,'text':text};original_r,original_g=namespace['routing_features'](result,prompt,len(prompt),list(range(n)),r,lms,combined)
  qs=len(prompt)-1;qe=len(prompt)+lms[0]['index']-1;actual_r,actual_g=extract(result.attentions,masks(prompt,text,combined,2),len(prompt),qs,qe)
  np.testing.assert_array_equal(original_r[0],actual_r);np.testing.assert_array_equal(original_g[0],actual_g)

if __name__=='__main__':unittest.main()
