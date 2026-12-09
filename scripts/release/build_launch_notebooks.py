"""Self-contained launch notebooks. Build only; never model inference."""
from pathlib import Path
import json,hashlib,base64,io,zipfile,ast
R=Path(__file__).resolve().parents[2];N=R/'notebooks';N.mkdir(exist_ok=True)
def payload(paths):
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(set(paths)):
   if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(R))
 b=buf.getvalue();return base64.b64encode(b).decode(),hashlib.sha256(b).hexdigest(),len(b)
def cell(kind,s):
 return dict(cell_type=kind,metadata={},source=s.splitlines(True),**({'outputs':[],'execution_count':None} if kind=='code' else {}))
def setup(paths,name,live=False):
 b,h,size=payload(paths)
 source=f'''import base64, hashlib, io, json, pathlib, subprocess, sys, time, zipfile
BOOT_STARTED = time.monotonic()
ROOT = pathlib.Path('/content/{name}')
blob = base64.b64decode({b!r})
assert hashlib.sha256(blob).hexdigest() == {h!r}
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    for name in archive.namelist():
        relative = pathlib.PurePosixPath(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        destination = ROOT / name
        if destination.exists():
            assert destination.read_bytes() == archive.read(name), 'Existing setup differs; preserve it and use a fresh runtime.'
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
print('Verified self-contained package. No GitHub URL, upload, or access token required.')
'''
 if live:source+='''subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
                'transformers==4.57.1', 'accelerate==1.10.1', 'safetensors==0.6.2', 'matplotlib>=3.7,<4'],
               check=True, timeout=180)
import torch
assert torch.cuda.is_available(), 'Choose Runtime > Change runtime type > T4 GPU, then run again. Use notebook02 for CPU-only verification.'
print('GPU:', torch.cuda.get_device_name(0))
'''
 return source,size

def write(name,cells):
 for c in cells:
  if c['cell_type']=='code':ast.parse(''.join(c['source']))
 nb=dict(nbformat=4,nbformat_minor=5,metadata={'colab':{'name':name},'kernelspec':{'display_name':'Python3','language':'python','name':'python3'}},cells=cells)
 (N/name).write_text(json.dumps(nb,indent=1)+'\n')
common=list((R/'src/procedural_monitor').glob('*.py'))+[R/'scripts/_bootstrap.py']
live_paths=common+list((R/'artifacts').glob('*.npz'))+[R/'artifacts/MANIFEST.json',R/'configs/qwen2_5_0_5b.yaml',R/'scripts/live_demo.py']+list((R/'examples/colab_demo').glob('*'))
source,size=setup(live_paths,'procedural_attention_live_pilot',True)
run='''# Live model inference on two selected archived reasoning traces.
# Outputs are preserved; a repeated display never pretends to be a fresh GPU run.
OUTPUT = ROOT / 'live_results'
if not (OUTPUT / 'report.json').exists():
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/live_demo.py'),
                             '--root', str(ROOT), '--output', str(OUTPUT)],
                            cwd=ROOT, capture_output=True, text=True, timeout=600)
    (ROOT / 'last_worker.log').write_text(result.stdout + '\\n' + result.stderr)
    if result.returncode:
        print((ROOT / 'last_worker.log').read_text()[-5000:])
        raise RuntimeError('Live run stopped. Original outputs are preserved; no cached substitution.')
else:
    print('Displaying saved results from this session; no new model run.')
from live_demo import show_report
report = json.loads((OUTPUT / 'report.json').read_text())
assert report['live_model_executed'] is True
show_report(report)
print('Total elapsed including notebook setup:', round(time.monotonic() - BOOT_STARTED, 2), 'seconds')
print('Recorded GPU run time:', report['created_utc'])
'''
correct=json.loads((R/'examples/colab_demo/correct.json').read_text())['generated_text']
edit=f'''# Optional: edit this continuation, enable the switch, then run this cell.
# The six-step source procedure stays fixed. This is exploration, not an accuracy study.
RUN_EDITED_EXAMPLE = False #@param {{type:"boolean"}}
CUSTOM_CONTINUATION = {correct!r}
if RUN_EDITED_EXAMPLE:
    edit_hash = hashlib.sha256(CUSTOM_CONTINUATION.encode()).hexdigest()[:12]
    edit_input = ROOT / ('edited_' + edit_hash + '.txt')
    edit_input.write_text(CUSTOM_CONTINUATION)
    edit_output = ROOT / ('edited_results_' + edit_hash)
    if not (edit_output / 'report.json').exists():
        completed = subprocess.run([sys.executable, str(ROOT / 'scripts/live_demo.py'),
                                    '--root', str(ROOT), '--output', str(edit_output),
                                    '--edited-file', str(edit_input)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=600)
        if completed.returncode:
            print(completed.stderr[-5000:])
            raise RuntimeError('Edited live replay stopped; no cached output substituted.')
    show_report(json.loads((edit_output / 'report.json').read_text()))
else:
    print('Edit the continuation and enable RUN_EDITED_EXAMPLE to run another actual model replay.')
'''
export='''# Download small output records only, never the base model or its cache.
from google.colab import files
out = pathlib.Path('/content/procedural_attention_demo_outputs.zip')
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in ROOT.rglob('*.json'):
        if any(part.startswith(('live_results','edited_results_')) for part in p.relative_to(ROOT).parts):
            z.write(p, p.relative_to(ROOT))
files.download(str(out))
'''
write('01_LIVE_DETECTOR_COLAB.ipynb',[cell('markdown','# Try the original attention monitor\n\n**Runtime → Change runtime type → T4 GPU**, then **Run all**. This self-contained notebook needs no local setup, repository URL or access token. It downloads the public pinned0.5B Qwen model and computes its internal signals on two genuine reasoning traces.\n\n**Status: prepared; a clean Colab GPU run has not yet been verified.** Runtime is measured in the output; “under five minutes” is a goal, not a measured promise. The main GPU worker has a10-minute timeout.\n\nThe default examples replay originally generated reasoning; they do not generate a new answer. The optional editable continuation triggers fresh model inference on your text. Scores and warnings always come from the actual frozen learned ensemble. These selected examples are demonstrations, not representative accuracy estimates.\n'),cell('code',source),cell('markdown','## Live scores, actual warning positions and checker\nBoth examples use the frozen six-step reference threshold. The dashboard shows the generated continuation, first alert, pre-completion status and risk curve.\n'),cell('code',run),cell('markdown','## Try your own continuation\nChange the text below and enable the switch. A reference threshold on edited text does not establish a new false-alarm guarantee. No gold label is assumed for your edit.\n'),cell('code',edit),cell('code',export)])
verify_paths=common+[R/'scripts/reproduce_tables.py']+list((R/'results/archived').glob('*.json'))
source2,size2=setup(verify_paths,'procedural_attention_cpu_verification')
write('02_VERIFY_ARCHIVED_RESULTS.ipynb',[cell('markdown','# Verify archived results — CPU only\n\nSelect **CPU**, then **Run all**. Self-contained; no GPU, base-model download, token or local setup. This recounts original predictions and repair outcomes, not fresh LM inference.\n'),cell('code',source2),cell('code',"result = subprocess.run([sys.executable, str(ROOT / 'scripts/reproduce_tables.py'), '--study', 'all'], cwd=ROOT, capture_output=True, text=True, check=True)\nverified = json.loads(result.stdout)\nassert verified['passed']\nfor study, methods in verified['results'].items():\n    print(study)\n    if isinstance(methods, dict):\n        for name, value in methods.items(): print(name, value)\n    else: print(methods)\nprint('Verified from original archived predictions; no new model inference.')\n")])
prm_paths=common+[R/'scripts/verify_prm_results.py',R/'results/archived/six_predictions.json']+list((R/'results/prm').glob('*'))
source3,size3=setup(prm_paths,'procedural_attention_prm_audit')
write('03_PRM_COMPARISON.ipynb',[cell('markdown','# Audit the completed Qwen PRM comparison\n\n**CPU → Run all.** This notebook recounts archived per-trajectory PRM and fusion decisions. It does **not** run a7B model or fit thresholds. The predeclared5% comparison had no fusion detection gain: PRM241/279versus fusion238/279, with7versus6false-alarm groups. Stricter operating-point results are exploratory and shown separately.\n'),cell('code',source3),cell('code',"result = subprocess.run([sys.executable, str(ROOT / 'scripts/verify_prm_results.py')], cwd=ROOT, capture_output=True, text=True, check=True)\naudit = json.loads(result.stdout)\nprint(audit['primary'])\nfor budget, methods in audit['operating_points'].items():\n    print('Calibration budget:', budget)\n    for name, counts in methods.items(): print(name, counts)\nprint('Saved-trigger recount passed. No new GPU forward passes or test tuning.')\n")])
print(json.dumps(dict(live_payload_bytes=size,cpu_payload_bytes=size2,prm_payload_bytes=size3,notebooks_prepared=3,clean_colab_live_run_verified=False),indent=2))
