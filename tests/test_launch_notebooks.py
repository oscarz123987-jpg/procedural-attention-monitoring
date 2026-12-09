"""Launch engineering checks only; never download or execute a language model."""
import unittest,pathlib,ast,json,base64,io,zipfile,hashlib,tempfile,sys,subprocess
P=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'scripts'));sys.path.insert(0,str(P/'src'))
class LaunchTests(unittest.TestCase):
 def test_notebook_syntax_and_embedded_payloads(self):
  for name in ['01_LIVE_DETECTOR_COLAB.ipynb','02_VERIFY_ARCHIVED_RESULTS.ipynb','03_PRM_COMPARISON.ipynb']:
   nb=json.loads((P/'notebooks'/name).read_text());self.assertEqual(nb['nbformat'],4)
   for c in nb['cells']:
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
   source=''.join(nb['cells'][1]['source']);tree=ast.parse(source)
   node=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b64decode');blob=base64.b64decode(ast.literal_eval(node.args[0]));self.assertIn(hashlib.sha256(blob).hexdigest(),source)
   with zipfile.ZipFile(io.BytesIO(blob)) as z:
    self.assertTrue(all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in z.namelist()))
    self.assertFalse(any(n.endswith(('.safetensors','.pdf')) for n in z.namelist()))
 def test_cached_examples_compute_real_warnings(self):
  from live_demo import run
  with tempfile.TemporaryDirectory() as out:
   report=run(P,out,live=False);a,b=report['records'];self.assertEqual(a['first_alert'],41);self.assertEqual(a['checker_first_alert'],48);self.assertTrue(a['alert_before_completion']);self.assertIsNone(b['first_alert']);self.assertFalse(report['live_model_executed'])
 def test_edits_cannot_use_cached_substitution(self):
  from live_demo import run
  with tempfile.TemporaryDirectory() as out:
   with self.assertRaises(ValueError):run(P,out,live=False,edited='Step2:edited')
 def test_prm_recount_preserves_negative_primary(self):
  result=subprocess.run([sys.executable,str(P/'scripts/verify_prm_results.py')],capture_output=True,text=True,check=True);x=json.loads(result.stdout);self.assertEqual(x['operating_points']['5']['prm']['caught'],241);self.assertEqual(x['operating_points']['5']['fusion']['caught'],238)
if __name__=='__main__':unittest.main()
