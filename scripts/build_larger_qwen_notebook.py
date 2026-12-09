"""Build self-contained Colab package. No base weights, research outcomes or reserved inputs."""
from pathlib import Path
import ast,base64,hashlib,io,json,zipfile
P=Path(__file__).resolve().parents[1];E=P/'experiments/larger_qwen';assets={}
for f in (P/'src/procedural_monitor').glob('*.py'):assets['src/procedural_monitor/'+f.name]=f.read_bytes()
for f in E.iterdir():
 if f.suffix=='.py' or f.name=='PROTOCOL.json':assets[f.name]=f.read_bytes()
for name,data in assets.items():
 if name.endswith('.py'):ast.parse(data.decode())
manifest={name:hashlib.sha256(data).hexdigest() for name,data in assets.items()};assets['SOURCE_MANIFEST.json']=(json.dumps(manifest,indent=2)+'\n').encode()
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in sorted(assets.items()):z.writestr(name,data)
blob=buf.getvalue();digest=hashlib.sha256(blob).hexdigest();payload=base64.b64encode(blob).decode()
setup=f'''# Self-contained setup: no uploads and no Hugging Face token needed.
import pathlib,json,hashlib,zipfile,io,base64,subprocess,sys,os
os.environ.update(USE_TF='0',TRANSFORMERS_NO_TF='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1')
ROOT=pathlib.Path('/content/larger_qwen_independent_v1')
PAYLOAD={payload!r}
blob=base64.b64decode(PAYLOAD)
assert hashlib.sha256(blob).hexdigest()=={digest!r}
if (ROOT/'RUN_STARTED.json').exists():
    raise RuntimeError('This run already started. Preserve it and use the final export cell; do not restart capture.')
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    for name in z.namelist():
        p=ROOT/name
        if p.exists():assert p.read_bytes()==z.read(name),'Existing source differs; preserved. Use a fresh runtime.'
        else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
for name,sha in json.loads((ROOT/'SOURCE_MANIFEST.json').read_text()).items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
print('Source package verified. Installing text-model dependencies; no model download yet.')
result=subprocess.run([sys.executable,'-m','pip','install','--quiet','transformers==4.57.1','accelerate==1.10.1','huggingface_hub==0.35.3','safetensors==0.6.2','scikit-learn==1.6.1','psutil==7.0.0','librosa==0.11.0'],capture_output=True,text=True,timeout=300)
(ROOT/'dependency_install.log').write_text(result.stdout+'\\n'+result.stderr)
assert result.returncode==0,'Dependency installation stopped. Run the export cell; logs are preserved.'
print('Setup complete. The next cell checks L4/A100 resources and synthetic engineering tests before downloading models.')
'''
run='''# One supervised attempt per model. No automatic capture restart.
import pathlib,json,subprocess,sys,time,os,psutil
ROOT=pathlib.Path('/content/larger_qwen_independent_v1')
assert (ROOT/'run_all.py').exists(),'Run setup first in this runtime.'
assert not (ROOT/'RUN_STARTED.json').exists(),'Existing run preserved; use export cell.'
def stop_owned_tree(child):
    try:
        descendants=psutil.Process(child.pid).children(recursive=True)
        for process in reversed(descendants):
            try:process.kill()
            except psutil.NoSuchProcess:pass
    except psutil.NoSuchProcess:pass
    if child.poll() is None:child.kill();child.wait()
with (ROOT/'supervision.log').open('w') as log:
    child=subprocess.Popen([sys.executable,str(ROOT/'run_all.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    started=time.monotonic();last=None;last_print=0
    try:
        while child.poll() is None:
            elapsed=time.monotonic()-started
            if elapsed>21660:
                stop_owned_tree(child)
                (ROOT/'CELL_STOP.json').write_text(json.dumps({'reason':'Six-hour notebook supervision cap','automatic_retry':False}))
                break
            status=ROOT/'LIVE_STATUS.json'
            if status.exists():
                value=status.read_text()
                if value!=last:
                    print(value,flush=True);last=value;last_print=elapsed
            elif elapsed-last_print>60:
                print(f'Preflight or model download in progress: {int(elapsed)} seconds. Logs are saved.',flush=True);last_print=elapsed
            time.sleep(15)
    finally:stop_owned_tree(child)
print('Supervisor exit code:',child.returncode)
if (ROOT/'SUPERVISOR_STOP.json').exists():print((ROOT/'SUPERVISOR_STOP.json').read_text())
if child.returncode and (ROOT/'supervision.log').exists():print((ROOT/'supervision.log').read_text()[-5000:])
if (ROOT/'ALL_MODELS_STATUS.json').exists():
    for result in json.loads((ROOT/'ALL_MODELS_STATUS.json').read_text()):
        print(result['model'])
        if 'REPORT.json' in result:
            r=result['REPORT.json'];print(r['results']['0.05'].get('verdict'))
            for method in ['routing','adapted_lookback','lookback_window8_logistic','generic_attention','cheap_hist_gradient_boosting','operation_guard','source_numeric_checker']:
                m=r['results']['0.05']['methods'][method];print(method,'caught',m['caught'],'of',m['incorrect_trajectories'],'FA groups',m['false_alarm_groups'],'of',m['negative_groups'])
        else:print('Stopped or did not qualify:',[name for name in result if name not in ['model','revision']])
print('Run the final export cell now and return the resultsZIP. A completed supervisor does not mean all models qualified.')
'''
export='''# This cell is independently usable after a guard stop; no dependence on prior variables.
import pathlib,json,zipfile
from google.colab import files
ROOT=pathlib.Path('/content/larger_qwen_independent_v1')
assert ROOT.exists(),'The study folder is not present in this runtime.'
INCLUDE_RAW_FEATURES=False  # Set True only if you also want the potentially multi-GB feature archive.
out=pathlib.Path('/content/Larger_Qwen_Independent_Results.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        relative=p.relative_to(ROOT)
        if any(part in ['models','__pycache__','.cache'] for part in relative.parts):continue
        if not INCLUDE_RAW_FEATURES and p.suffix=='.npz' and p.parent.name in ['development','calibration','test']:continue
        z.write(p,relative)
print('Exported',round(out.stat().st_size/1024**2,1),'MiB. Includes traces, trained detectors, frozen thresholds, token-risk predictions and reports. Base-model weights are excluded.')
print('Raw features included:',INCLUDE_RAW_FEATURES,'; keep this runtime alive if you want a separate full feature export.')
files.download(str(out))
'''
def cell(kind,s):return dict(cell_type=kind,metadata={},source=s.splitlines(True),**({'execution_count':None,'outputs':[]} if kind=='code' else {}))
intro='''# Independent larger-Qwen evaluation

**Runtime → Change runtime type → L4 GPU or A100 GPU → Save. Then Runtime → Run all.** T4 has insufficient memory for the complete three-model study. Use a fresh runtime. No uploads or Hugging Face token are needed.

Models: **Qwen2.5-1.5B, 3B, 7B**. Each gets independent newly trained detector weights and separate calibration. A fixed pilot chooses among8/12/16/24steps; a model with insufficient errors stops. The task remains synthetic procedures, not clinical validation.

There are96development,100calibration and150test problem groups per qualifying model, with two paired answers per group. Training and calibration precede the frozen test. Controls include generic attention, hidden-state probes, adapted and window-logistic Lookback, confidence, cheap learned controls and source checks. No test-based threshold selection or retries.

**Time:** budget roughly2–5hours for the full study, depending on GPU, selected lengths and download speed. Each model has a90-minute capture/training cap, plus15minutes for download; total supervision is capped at6hours. Stops and negative results are retained. You may be charged for Colab GPU usage under your existing plan; this notebook does not buy resources.

**Afterward:** return `Larger_Qwen_Independent_Results.zip` from the last cell. Run that export cell even after an error. Do not restart the capture. Large raw feature arrays remain on the runtime unless you explicitly include them in the export; original traces, model revisions, trained heads, per-token risks and reports are exported by default. Existing project reserved data are neither included nor accessed.
'''
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(colab=dict(name='Larger_Qwen_Independent_Evaluation.ipynb'),kernelspec=dict(display_name='Python3',name='python3')),cells=[cell('markdown',intro),cell('code',setup),cell('code',run),cell('code',export)])
for c in nb['cells']:
 if c['cell_type']=='code':ast.parse(''.join(c['source']))
out=P/'notebooks/Larger_Qwen_Independent_Evaluation.ipynb';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(nb,indent=1))
(E/'PACKAGE_VERIFICATION.json').write_text(json.dumps(dict(asset_files=len(assets),package_bytes=len(blob),package_sha256=digest,notebook=str(out.relative_to(P)),new_pretrained_model_runs=0,existing_reserved_data_included=False,python_and_notebook_syntax_passed=True),indent=2)+'\n');print(out)
