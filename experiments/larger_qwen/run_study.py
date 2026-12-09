"""Bounded, no-restart three-model evaluation. All results are new procedural studies."""
import argparse,collections,gc,hashlib,json,os,re,shutil,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src' if (ROOT/'src').exists() else ROOT.parents[1]/'src'),str(ROOT)]
os.environ.update(USE_TF='0',TRANSFORMERS_NO_TF='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DOWNLOAD_TIMEOUT='60',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
import numpy as np
from study_core import source_items,exact_label,source_risks,cheap_features,window_features,outcome,metrics,bootstrap_contrast
from procedural_monitor.model_adapter import AdapterSpec,HFReplayAdapter
from procedural_monitor.training import load_records,fit_pair
from procedural_monitor.routing_detector import TrainedBundle
from procedural_monitor.calibration import choose_threshold
from procedural_monitor.hidden_state_probe import rolling
from procedural_monitor.monitoring import hybrid_trigger

G=1024**3;PROTOCOL=json.loads((ROOT/'PROTOCOL.json').read_text());START=None;MODEL=None;GENERATION_CALLS=0

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_sources():
    for name,digest in json.loads((ROOT/'SOURCE_MANIFEST.json').read_text()).items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Frozen source changed: '+name)
def guard():
    import psutil,torch
    if START is not None and time.monotonic()-START>5400:raise RuntimeError('Per-model90-minute limit')
    if psutil.virtual_memory().available<G:raise RuntimeError('1GiB available-host-RAM floor')
    if shutil.disk_usage(ROOT).free<8*G:raise RuntimeError('8GiB disk reserve')
    if torch.cuda.max_memory_allocated()>torch.cuda.get_device_properties(0).total_memory-512*1024**2:raise RuntimeError('GPU allocation margin exceeded')
    if GENERATION_CALLS>852:raise RuntimeError('852-generation-call limit')
def status(stage,**extra):save(ROOT/'LIVE_STATUS.json',dict(model=MODEL,stage=stage,generation_calls=GENERATION_CALLS,elapsed=round(time.monotonic()-START,1) if START else None,**extra))
def offsets(ids,tok,text):
    prior='';spans=[]
    for i in range(len(ids)):
        cur=tok.decode(ids[:i+1],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if not cur.startswith(prior):raise RuntimeError('Nonmonotonic token decoding; no heuristic span substitution')
        spans.append([len(prior),len(cur)]);prior=cur
    if prior!=text:raise RuntimeError('Token/text mismatch')
    return spans

def generate(adapter,item,folder,features=False,config_hash=None):
    global GENERATION_CALLS
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    guard();tok=adapter.tokenizer;prompt=adapter.format_prompt(item['arm']['prompt'],item['arm']['prefill']);pids=tok(prompt,add_special_tokens=False,return_tensors='pt')['input_ids'].to('cuda');plen=pids.shape[1];length=len(item['problem']['steps']);maximum=32*length
    if plen+maximum>1536:raise RuntimeError('Declared prompt plus generation cap exceeds1536tokens')
    class Stop(StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            guard();text=tok.decode(input_ids[0,plen:].tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False)
            return bool(re.search(r'(?m)^Step\s+'+str(length)+r':[^\n]*\n',text))
    GENERATION_CALLS+=1
    with torch.inference_mode():ids=adapter.model.generate(input_ids=pids,attention_mask=torch.ones_like(pids),max_new_tokens=maximum,do_sample=False,num_beams=1,temperature=None,top_p=None,top_k=None,repetition_penalty=1.,pad_token_id=tok.eos_token_id,stopping_criteria=StoppingCriteriaList([Stop()]))
    allids=ids[0].tolist();generated=allids[plen:];text=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False);spans=offsets(generated,tok,text)
    if not spans or not any(b>a for a,b in spans):raise RuntimeError('Empty generation; preserve stop rather than fabricate feature rows')
    lab,wrong,onset,y=exact_label(item,text,spans);end=max(i for i,(a,b) in enumerate(spans) if b>a)
    record=dict(item,text=text,prompt=prompt,prompt_ids=allids[:plen],generated_ids=generated,token_spans=spans,wrong=wrong,complete=lab['complete'],onset=onset,end=end,label=lab,n=len(spans),unknown_onset_fallback=bool(wrong and onset is None),weight=.5)
    path=folder/(hashlib.sha256(item['key'].encode()).hexdigest()+'.json');save(path,record)
    if features:
        guard();data=adapter.evaluate_tokenized(prompt,text,item['problem']['steps'],allids,plen,spans,include_token_controls=True);data['cheap']=cheap_features(data['cheap'],text,spans,plen,length);data['y']=y;data['config_sha256']=np.asarray(config_hash)
        values={k:v for k,v in data.items() if isinstance(v,np.ndarray)}
        # Store states/native ratios compactly. Training expands one case at a time.
        values['states']=values['states'].astype(np.float16)
        if not all(np.isfinite(v).all() for k,v in values.items() if k!='config_sha256'):raise RuntimeError('Nonfinite model capture')
        featurefile=path.with_suffix('.npz');np.savez_compressed(featurefile,**values);record['feature_path']=featurefile.name;record['feature_sha256']=sha(featurefile);save(path,record)
    status(item['phase'],completed_item=item['key']);return record

def collect(adapter,phase,length,count,folder,seen,config_hash,features=True):
    folder.mkdir(exist_ok=False);items=source_items(phase,length,count);signatures={q['signature'] for q in items}
    if signatures&seen:raise RuntimeError('Source signature overlaps phases; no replacement')
    if len(signatures)!=count:raise RuntimeError('Source signature collision within phase')
    seen.update(signatures);rows=[]
    for q in items:rows.append(generate(adapter,q,folder,features,config_hash))
    return rows

def fit_banks(folder,records,cfg):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    import joblib
    manifest=dict(model_name=cfg['model_name'],revision=cfg['revision'],config_sha256=sha(folder/'config.json'),records=[dict(key=r['key'],group=r['group'],role='development',path='development/'+r['feature_path'],sha256=r['feature_sha256']) for r in records]);save(folder/'TRAINING_INPUT.json',manifest)
    _,rows=load_records(folder/'TRAINING_INPUT.json')
    for r in rows:r['routing_features']=r['attention']
    groups=sorted({r['group'] for r in rows});members={v:[] for v in ['routing','generic','lookback']};hashes={v:{} for v in members};folds=[];controls=[]
    for view in members:(folder/view).mkdir()
    for seed in [7,42,137]:
        ordered=sorted(groups,key=lambda g:hashlib.sha256((str(seed)+'|'+g).encode()).hexdigest());assignment={g:i%5 for i,g in enumerate(ordered)}
        for fold in range(5):
            guard();eligible=[g for g in groups if assignment[g]!=fold];np.random.default_rng(seed*100+fold).shuffle(eligible);validation=set(eligible[:int(.3*len(eligible))]);fit=set(eligible)-validation;held=set(groups)-set(eligible);rr=[r for r in rows if r['group'] in fit]
            folds.append(dict(seed=seed,fold=fold,fit_groups=sorted(fit),inner_validation_groups=sorted(validation),held_development_groups=sorted(held)));probe=None
            for view in members:
                for r in rr:r['attention']=r['routing_features' if view=='routing' else view]
                probe,head=fit_pair(rr,seed*100+fold,probe_weights=probe)
                member=dict(seed=seed,fold=fold)
                for kind,value in [('probe',probe),('routing',head)]:
                    name=f'{kind}_s{seed}_f{fold}.npz';np.savez_compressed(folder/view/name,**value);member[kind]=name;hashes[view][name]=sha(folder/view/name)
                members[view].append(member)
            # Same fit groups for cheap and published-algorithm controls.
            cheap=np.concatenate([r['cheap'] for r in rr]);y=np.concatenate([r['y'] for r in rr]);weights=np.concatenate([r['w'] for r in rr]);scale=StandardScaler().fit(cheap)
            lr=LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=seed*100+fold).fit(scale.transform(cheap),y,sample_weight=weights)
            counts=np.bincount(y,weights=weights,minlength=2);cw=counts.sum()/(2*counts)
            hgb=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1,early_stopping=False,random_state=seed*100+fold).fit(cheap,y,sample_weight=weights*cw[y])
            xx=[];yy=[]
            for r in rr:
                x,target=window_features(r['native_lookback'],r['y']);xx.append(x);yy.append(target)
            nx=np.concatenate(xx);ny=np.concatenate(yy)
            if len(np.unique(ny))!=2:raise RuntimeError('Native-window control fit lacks a class; no fallback')
            native=LogisticRegression(max_iter=1000,C=1,class_weight=None).fit(nx,ny)
            name=f'controls_s{seed}_f{fold}.joblib';joblib.dump(dict(scale=scale,cheap_lr=lr,cheap_hgb=hgb,native=native),folder/name,compress=3);controls.append(name);status('training',seed=seed,fold=fold)
            del xx,yy,nx,ny,cheap,y,weights,scale,lr,hgb,native;gc.collect()
    for view in members:
        width=rows[0]['routing_features' if view=='routing' else view].shape[1]+17
        save(folder/view/'bundle.json',dict(feature_view=view,model_name=cfg['model_name'],revision=cfg['revision'],config_sha256=manifest['config_sha256'],feature_dimension=width,members=members[view],sha256=hashes[view],all_development_groups=groups,folds=folds,scientific_status='Model-specific newly trained bank; awaiting separate calibration/test'))
    save(folder/'CONTROL_FILES.json',controls);del rows;gc.collect()

def risk_rows(folder,records,phase):
    import joblib
    banks={v:TrainedBundle(folder/v,MODEL) for v in ['routing','generic','lookback']};controls=[joblib.load(folder/n) for n in json.loads((folder/'CONTROL_FILES.json').read_text())];result=[]
    (folder/(phase+'_risks')).mkdir()
    for record in records:
        guard()
        featurefile=folder/phase/record['feature_path']
        if sha(featurefile)!=record['feature_sha256']:raise RuntimeError('Raw capture hash mismatch')
        with np.load(featurefile,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        if str(data['config_sha256'])!=sha(folder/'config.json'):raise RuntimeError('Raw capture/config binding mismatch')
        states=data['states'].astype(np.float32).reshape(record['n'],-1);risks={}
        for view,bank in banks.items():
            pred=bank.predict(states,data['attention' if view=='routing' else view],data['prior'],data['indices']);risks[view if view=='routing' else 'generic_attention' if view=='generic' else 'adapted_lookback']=pred['corrected']
            if view=='routing':risks['hidden_state_probe']=pred['baseline']
        risks['confidence']=1-data['cheap'][:,0];lr=np.zeros(record['n']);hgb=lr.copy();native=lr.copy();nx,_=window_features(data['native_lookback'])
        for c in controls:
            lr+=c['cheap_lr'].predict_proba(c['scale'].transform(data['cheap']))[:,1]/len(controls);hgb+=c['cheap_hgb'].predict_proba(data['cheap'])[:,1]/len(controls)
            if len(nx):native[7:]+=c['native'].predict_proba(nx)[:,1]/len(controls)
        risks.update(cheap_logistic=lr,cheap_hist_gradient_boosting=hgb,lookback_window8_logistic=native)
        risks['operation_guard'],risks['source_numeric_checker']=source_risks(record['problem'],record['text'],record['token_spans'])
        riskfile=folder/(phase+'_risks')/(hashlib.sha256(record['key'].encode()).hexdigest()+'.npz');np.savez_compressed(riskfile,**risks);result.append(dict(key=record['key'],group=record['group'],wrong=record['wrong'],complete=record['complete'],onset=record['onset'],end=record['end'],weight=.5,split='calibration' if phase=='calibration' else 'evaluation',risks=risks,risk_file=str(riskfile.relative_to(folder))))
    return result

def report(folder,rows,rules):
    results={};learned=[m for m in rows[0]['risks'] if m not in ['operation_guard','source_numeric_checker']]
    for target,rr in rules.items():
        outcomes={m:[outcome(r,r['risks'][m],rr.get(m),m not in learned) for r in rows] for m in rows[0]['risks']}
        for method in list(outcomes):
            hybrid=[]
            for index,r in enumerate(rows):
                source=hybrid_trigger(outcomes['operation_guard'][index]['trigger'],outcomes['source_numeric_checker'][index]['trigger']);o=outcomes[method][index].copy();o['trigger']=hybrid_trigger(o['trigger'],source);o['early']=o['trigger'] is not None and o['trigger']<o['end'];o['score']=max(o['score'],float(source is not None));hybrid.append(o)
            outcomes[method+'+source']=hybrid
        save(folder/f'TEST_OUTCOMES_{target}.json',outcomes);summaries={m:metrics(v) for m,v in outcomes.items()};entry=dict(nominal_calibration_target=float(target),methods=summaries,comparisons={},test_tuning_performed=False)
        enough=sum(r['wrong'] for r in rows)>=20 and len({r['group'] for r in rows if not r['wrong']})>=80
        if target=='0.05' and enough:
            for candidate in ['routing','routing+source']:
                comparators=[m for m in outcomes if m!=candidate and (m.endswith('+source')==candidate.endswith('+source'))]
                for c in comparators:
                    guard();contrast=bootstrap_contrast(outcomes[candidate],outcomes[c]);ca=summaries[candidate];cb=summaries[c];difference=ca['detection']-cb['detection'];supported=contrast['available'] and contrast['catch_difference_simultaneous'][0]>0 and ca['observed_group_fpr']<=.05 and ca['false_alarm_groups']<=cb['false_alarm_groups']
                    entry['comparisons'][candidate+' minus '+c]=dict(catch_difference=difference,fpr_difference=ca['observed_group_fpr']-cb['observed_group_fpr'],supported=bool(supported),**contrast)
            entry['all_primary_controls_beaten']=all(v['supported'] for k,v in entry['comparisons'].items() if k.startswith('routing minus '));entry['verdict']='SUPPORTED against all primary controls' if entry['all_primary_controls_beaten'] else 'NOT SUPPORTED against all primary controls; report individual contrasts and achieved false alarms'
        elif target=='0.05':entry['verdict']='Insufficient wrong test answers or correct groups for inferential verdict; no test-based rescue or tuning'
        else:entry['verdict']='Secondary1%descriptive operating point; no separate primary claim'
        results[target]=entry
    save(folder/'REPORT.json',dict(model=MODEL,revision=json.loads((folder/'config.json').read_text())['revision'],test_trajectories=len(rows),test_groups=len({r['group'] for r in rows}),results=results,existing_project_reserved_opened=False,scope='Fresh procedural model-size study; not biomedical validation'))

def model_run(index):
    global START,MODEL
    import torch,psutil
    torch.manual_seed(20261206);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    verify_sources();locks=json.loads((ROOT/'MODEL_LOCK.json').read_text());lock=locks[index];MODEL=lock['model_name'];slug=MODEL.split('/')[-1];folder=ROOT/'runs'/slug
    if folder.exists():raise RuntimeError('Existing model run preserved; no automatic restart')
    folder.mkdir(parents=True);START=time.monotonic();torch.cuda.reset_peak_memory_stats();status('loading')
    cfg=json.loads((ROOT/'configs'/f'{slug}.json').read_text())
    if sha(ROOT/'configs'/f'{slug}.json')!=lock['config_sha256']:raise RuntimeError('Locked model config changed')
    save(folder/'config.json',cfg);config_hash=sha(folder/'config.json')
    spec=AdapterSpec(MODEL,cfg['revision'],tuple(cfg['attention_layers']),tuple(cfg['hidden_layers']),max_sequence_tokens=1536,model_type='qwen2',dtype='float16')
    adapter=HFReplayAdapter(spec,device='cuda',model_path=str(ROOT/'models'/slug));seen=set();chosen=None;qual=[]
    for length in [8,12,16,24]:
        rows=collect(adapter,'pilot',length,20,folder/f'pilot{length}',seen,config_hash,False);complete=sum(r['complete'] for r in rows);wrong=sum(r['wrong'] for r in rows);passed=complete>=38 and 4<=wrong<=20;qual.append(dict(length=length,complete=complete,wrong=wrong,passed=passed));save(folder/'QUALIFICATION.json',dict(candidates=qual,chosen_length=length if passed else None))
        if passed:chosen=length;break
        if wrong>20:break
    if chosen is None:save(folder/'QUALIFICATION_STOP.json',dict(reason='No length passed unchanged competence/error-mix gates',test_opened=False));return
    dev=collect(adapter,'development',chosen,96,folder/'development',seen,config_hash);wrong=[r for r in dev if r['wrong']];gates=dict(wrong_at_least16=len(wrong)>=16,wrong_groups_at_least8=len({r['group'] for r in wrong})>=8,correct_groups_at_least16=len({r['group'] for r in dev if not r['wrong']})>=16,format_at_least95pct=sum(r['complete'] for r in dev)/len(dev)>=.95);positive_landmarks=0
    for r in dev:
        with np.load(folder/'development'/r['feature_path'],allow_pickle=False) as z:positive_landmarks+=int(z['y'][z['indices']].sum())
    gates['positive_landmarks_at_least16']=positive_landmarks>=16;save(folder/'DEVELOPMENT_GATE.json',gates)
    if not all(gates.values()):save(folder/'DEVELOPMENT_STOP.json',dict(reason='Unchanged development qualification gate failed',test_opened=False));return
    fit_banks(folder,dev,cfg);cal=collect(adapter,'calibration',chosen,100,folder/'calibration',seen,config_hash);negative={r['group'] for r in cal if not r['wrong']}
    if len(negative)<80:save(folder/'CALIBRATION_STOP.json',dict(reason='Fewer than80correct calibration groups',test_opened=False));return
    calrows=risk_rows(folder,cal,'calibration');rules={}
    for target in [.05,.01]:rules[str(target)]={m:choose_threshold(calrows,[r['risks'][m] for r in calrows],target=target) for m in calrows[0]['risks'] if m not in ['operation_guard','source_numeric_checker']}
    verify_sources();save(folder/'THRESHOLDS.json',rules);frozen={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and (p.suffix=='.joblib' or p.name in ['THRESHOLDS.json','bundle.json','config.json'] or p.parent.name in ['routing','generic','lookback'])};save(folder/'PRE_TEST_FREEZE.json',dict(hashes=frozen,calibration_groups=sorted({r['group'] for r in cal}),development_groups=sorted({r['group'] for r in dev}),selected_length=chosen))
    test=collect(adapter,'test',chosen,150,folder/'test',seen,config_hash);tests=risk_rows(folder,test,'test')
    for name,digest in frozen.items():
        if sha(folder/name)!=digest:raise RuntimeError('Frozen method changed while test was captured')
    verify_sources();report(folder,tests,rules);save(folder/'COMPLETE.json',dict(generation_calls=GENERATION_CALLS,seconds=time.monotonic()-START,method_freeze_unchanged=True,existing_project_reserved_opened=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model-index',type=int,required=True);a=parser.parse_args()
    try:model_run(a.model_index)
    except BaseException as error:
        slug=PROTOCOL['models'][a.model_index].split('/')[-1];folder=ROOT/'runs'/slug;save(folder/'STOP.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),automatic_retry=False));raise
