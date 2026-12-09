"""One run per declared model, bounded child processes; no model/capture restart."""
import hashlib,json,os,platform,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
os.environ.update(USE_TF='0',TRANSFORMERS_NO_TF='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
ROOT=Path(__file__).resolve().parent;G=1024**3

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def kill(child):
    if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
def main():
    import torch,psutil,numpy,transformers,sklearn
    if (ROOT/'RUN_STARTED.json').exists():raise RuntimeError('Existing run preserved. Export results, do not restart capture.')
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<22*G:raise RuntimeError('Select an L4 or A100 GPU with at least22GiB, notT4')
    if psutil.virtual_memory().available<8*G:raise RuntimeError('Need8GiB available hostRAM')
    if shutil.disk_usage(ROOT).free<30*G:raise RuntimeError('Need30GiB free cloud disk before starting')
    expected=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name,sha in expected.items():
        if digest(ROOT/name)!=sha:raise RuntimeError('Source integrity check failed: '+name)
    for command in [[sys.executable,'-m','unittest','discover','-s',str(ROOT),'-p','test_study.py','-v'],[sys.executable,str(ROOT/'preflight.py')]]:
        check=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=90)
        (ROOT/('unit_preflight.log' if 'unittest' in command else 'torch_preflight.log')).write_text(check.stdout+'\n'+check.stderr)
        if check.returncode:raise RuntimeError('Engineering preflight failed before model download')
    protocol=json.loads((ROOT/'PROTOCOL.json').read_text());save(ROOT/'RUN_STARTED.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),protocol_sha256=digest(ROOT/'PROTOCOL.json'),source_manifest_sha256=digest(ROOT/'SOURCE_MANIFEST.json'),automatic_retry=False))
    save(ROOT/'RUNTIME.json',dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,numpy=numpy.__version__,sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(0),gpu_GiB=torch.cuda.get_device_properties(0).total_memory/G))
    from huggingface_hub import HfApi
    from transformers import AutoConfig
    api=HfApi();locks=[];(ROOT/'configs').mkdir();start=time.monotonic()
    # Resolve all revisions and freeze all architecture configs before any generation.
    for name in protocol['models']:
        revision=api.model_info(name,token=False,timeout=30).sha;cfg=AutoConfig.from_pretrained(name,revision=revision,token=False,trust_remote_code=False)
        if cfg.model_type!='qwen2':raise RuntimeError('Unexpected architecture; no checkpoint substitution')
        layers=[int(cfg.num_hidden_layers*f)-1 for f in [.25,.5,.75]];slug=name.split('/')[-1];config=dict(model_name=name,revision=revision,model_type='qwen2',attention_layers=layers,hidden_layers=[l+1 for l in layers],head_indices=None,num_hidden_layers=cfg.num_hidden_layers,num_attention_heads=cfg.num_attention_heads,feature_dimension=len(layers)*cfg.num_attention_heads*8+17,hidden_size=cfg.hidden_size,dtype='float16',max_sequence_tokens=1536)
        save(ROOT/'configs'/f'{slug}.json',config);locks.append(dict(model_name=name,revision=revision,config_sha256=digest(ROOT/'configs'/f'{slug}.json')))
    save(ROOT/'MODEL_LOCK.json',locks)
    for index,lock in enumerate(locks):
        if time.monotonic()-start>21600:raise RuntimeError('Six-hour total supervision cap')
        slug=lock['model_name'].split('/')[-1];modeldir=ROOT/'models'/slug;logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
        if modeldir.exists():raise RuntimeError('Existing model directory preserved; no retry')
        script="from huggingface_hub import snapshot_download; snapshot_download(repo_id="+repr(lock['model_name'])+",revision="+repr(lock['revision'])+",local_dir="+repr(str(modeldir))+",token=False,max_workers=1,allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'])"
        with (logdir/(slug+'_download.log')).open('w') as log:
            child=subprocess.Popen([sys.executable,'-c',script],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:child.wait(timeout=900)
            except subprocess.TimeoutExpired:
                kill(child);save(ROOT/'runs'/slug/'DOWNLOAD_STOP.json',dict(reason='900-second download cap',automatic_retry=False));shutil.rmtree(modeldir,ignore_errors=True);continue
        if child.returncode:
            save(ROOT/'runs'/slug/'DOWNLOAD_STOP.json',dict(reason='Download failure',exit_code=child.returncode,automatic_retry=False));shutil.rmtree(modeldir,ignore_errors=True);continue
        # Record byte fingerprints; official revision was locked before capture.
        files={str(p.relative_to(modeldir)):digest(p) for p in modeldir.rglob('*') if p.is_file() and '.cache' not in p.parts};save(ROOT/'MODEL_FILES'/f'{slug}.json',files)
        try:
            with (logdir/(slug+'_worker.log')).open('w') as log:
                child=subprocess.Popen([sys.executable,str(ROOT/'run_study.py'),'--model-index',str(index)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);runstart=time.monotonic()
                try:
                    while child.poll() is None:
                        if time.monotonic()-runstart>5460 or time.monotonic()-start>21600:
                            kill(child);save(ROOT/'runs'/slug/'SUPERVISOR_STOP.json',dict(reason='Hard time cap',automatic_retry=False));break
                        if (ROOT/'LIVE_STATUS.json').exists():print((ROOT/'LIVE_STATUS.json').read_text(),flush=True)
                        time.sleep(15)
                finally:kill(child)
            if child.returncode and not (ROOT/'runs'/slug/'STOP.json').exists():save(ROOT/'runs'/slug/'PROCESS_STOP.json',dict(exit_code=child.returncode,automatic_retry=False))
        finally:
            # This exact directory contains only this study's cloud-downloaded LM files.
            if modeldir.parent==ROOT/'models':shutil.rmtree(modeldir)
    summary=[]
    for lock in locks:
        folder=ROOT/'runs'/lock['model_name'].split('/')[-1];state={'model':lock['model_name'],'revision':lock['revision']}
        for name in ['REPORT.json','QUALIFICATION_STOP.json','DEVELOPMENT_STOP.json','CALIBRATION_STOP.json','STOP.json','DOWNLOAD_STOP.json','SUPERVISOR_STOP.json','PROCESS_STOP.json']:
            if (folder/name).exists():state[name]=json.loads((folder/name).read_text())
        summary.append(state)
    save(ROOT/'ALL_MODELS_STATUS.json',summary);save(ROOT/'SUPERVISION_COMPLETE.json',dict(seconds=time.monotonic()-start,models_finished_supervision=len(summary),does_not_mean_all_models_qualified=True));print('Finished supervision. Run the export cell and return the resultsZIP.',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(ROOT/'SUPERVISOR_STOP.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),automatic_retry=False));raise
