"""Frozen ensemble; calibration first, then once-only independent test."""
import argparse,json,time
import numpy as np
import torch
import bench_data as bd
import final_development_run as fr
import final_revision_calibration as cal
import paired_propagation_pilot as pp
import attention_provenance_robustness as ar
import temporal_experiment as t
from rthd_propagation import rolling
from temporal_experiment_data import RUN
METHODS=('baseline','prompt','generic','routing','instruction_only')
OUT=RUN/'attention_independent_confirmation'

def directory(seed,mode):return RUN/(f'attention_provenance_fp32_robustness_s{seed}' if seed!=7 or mode=='instruction_only' else 'attention_provenance_fp32_fit')

def manifest():
    paths=[bd.HERE/n for n in ('ATTENTION_INDEPENDENT_CONFIRMATION.md','attention_confirmation.py','attention_confirmation_capture.py','attention_provenance_robustness.py','paired_propagation_pilot.py','final_revision_calibration.py','final_development_run.py','temporal_experiment.py','bench_data.py')]
    for seed in (7,42,137):
        for fold in range(5):
            paths.append(RUN/f'residual_diagnostic/baseline_s{seed}_f{fold}.pt')
            for mode in METHODS[1:]:paths.append(directory(seed,mode)/f'{mode}_f{fold}.pt')
    return {str(p.relative_to(bd.HERE)):bd.file_sha(p) for p in paths}

def freeze():
    if OUT.exists() or (RUN/'FROZEN.json').exists():raise ValueError('Preserve existing freeze.')
    OUT.mkdir();m=manifest();bundle=bd.sha(m)
    fr.save(OUT/'manifest.json',m);fr.save(OUT/'adoption.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),new_study_after_prior_failures=True,selected_on_development=True,frozen_detector_sha256=bundle,methods=list(METHODS)))
    fr.save(RUN/'FROZEN.json',dict(frozen_detector_sha256=bundle,unsealed_roles=['calibration'],study='attention_independent_confirmation',protocol_sha256=bd.file_sha(bd.HERE/'ATTENTION_INDEPENDENT_CONFIRMATION.md')))
    print('Frozen all fifteen model/head pairs per method; calibration only authorized.',flush=True)

def verify():
    expected=json.loads((OUT/'manifest.json').read_text())
    if manifest()!=expected:raise ValueError('Frozen inference source or weights changed.')
    return bd.sha(expected)

def models():
    out=[]
    for seed in (7,42,137):
        for fold in range(5):
            b=t.init_model(2688,'aligned',seed*100+fold);b.load_state_dict(torch.load(RUN/f'residual_diagnostic/baseline_s{seed}_f{fold}.pt',weights_only=True));b.eval();heads={}
            for mode in METHODS[1:]:
                saved=torch.load(directory(seed,mode)/f'{mode}_f{fold}.pt',weights_only=True)
                h=ar.Head(saved['mean'].numpy(),saved['scale'].numpy(),mode);h.load_state_dict(saved['state']);heads[mode]=h.eval()
            out.append((b,heads))
    return out

def prior(p,lms):
    features=[]
    for s in lms:
        k=s['step'];o=p['steps'][k-1];before=p['steps'][k-2] if k>1 else {};after=p['steps'][k] if k<len(p['steps']) else {}
        f=[float(o['kind']==a) for a in ('add','sub','mul')]+[o['arg']/15,k/5,float(before.get('kind')==o['kind']),float(before.get('arg')==o['arg']),float(after.get('kind')==o['kind']),float(after.get('arg')==o['arg'])]
        features.append(f+[0.]*(17-len(f)))
    return np.array(features,np.float32).reshape(-1,17)

def evaluate(role):
    bundle=verify();torch.set_num_threads(2)
    if role=='test':
        if (OUT/'test_report.json').exists():raise ValueError('Once-only test already evaluated; read its report.')
        frozen=json.loads((RUN/'FROZEN.json').read_text())
        if frozen.get('thresholds_sha256')!=bd.file_sha(OUT/'thresholds.json'):raise ValueError('Calibration thresholds not frozen.')
    records=bd.load_outputs(RUN,role,purpose='frozen_attention_confirmation_'+role)
    records=[q for q in records if q['problem']['family']=='chain' and q['arm']['arm'] in ('clean','irrelevant')]
    if len(records)!=160 or len({q['arm']['group_id'] for q in records})!=80:raise ValueError('Confirmation incomplete or population changed.')
    ensemble=models();rows=[];risks={m:[] for m in METHODS}
    for q in records:
        _,p=bd.out_paths(RUN,dict(role=role,problem=q['problem'],arm=q['arm']))
        with np.load(p) as z:h=z['states'].astype(np.float32)
        n=len(h);v=h/np.maximum(np.linalg.norm(h,axis=2,keepdims=True),1e-8);lm=pp.landmarks(q);x=np.concatenate([v.reshape(n,-1),(v-v[0]).reshape(n,-1)],1)[[s['index'] for s in lm]]
        r=dict(key=q['key'],group=q['arm']['group_id'],family='chain',arm=q['arm']['arm'],n=n,end=max(i for i,(a,b) in enumerate(q['token_spans']) if b>a),complete=q['label']['complete'],wrong=not(q['label']['complete'] and q['label']['final_state_correct']),onset=(q['token_states']['global'] or {}).get('onset_token'),weight=.5,x=x,landmarks=lm,prior=prior(q['problem'],lm))
        with np.load(RUN/'attention_confirmation_capture'/(q['key']+'.npz')) as z:
            assert z['indices'].tolist()==[s['index'] for s in lm]
            for mode in ('generic','routing'):r['attention_'+mode]=z[mode].astype(np.float32)
        pool=torch.from_numpy(rolling(h.reshape(n,-1),8));acc={m:np.zeros(n,np.float64) for m in METHODS}
        for b,heads in ensemble:
            with torch.no_grad():raw=b.mlp(pool);base=(raw[:,1]-raw[:,0]).numpy()
            for mode in METHODS:
                delta=np.zeros(n,np.float32)
                if mode!='baseline' and len(lm):
                    for s,value in zip(lm,heads[mode].values(r)):delta[s['index']:]=value
                acc[mode]+=torch.sigmoid(torch.from_numpy(base+delta)).numpy()
        for mode in METHODS:risks[mode].append(acc[mode]/len(ensemble))
        rows.append(r)
    if role=='calibration':
        rules={m:cal.choose_threshold(rows,risks[m],target=.10,conservative=True) for m in METHODS}
        fr.save(OUT/'thresholds.json',rules);fr.save(OUT/'calibration_counts.json',dict(trajectories=len(rows),groups=80,correct=sum(not r['wrong'] for r in rows),incorrect=sum(r['wrong'] for r in rows),methods=rules))
        frozen=json.loads((RUN/'FROZEN.json').read_text());fr.save(OUT/'calibration_only_freeze.json',frozen)
        frozen.update(unsealed_roles=['calibration','test'],thresholds_sha256=bd.file_sha(OUT/'thresholds.json'));fr.save(RUN/'FROZEN.json',frozen)
        print('Calibration rules fixed and hashed; test now authorized.',flush=True)
    else:
        rules=json.loads((OUT/'thresholds.json').read_text());results={m:[fr.output(r,s,rules[m],0) for r,s in zip(rows,risks[m])] for m in METHODS}
        fr.save(OUT/'test_outcomes.json',results);report=dict(independent_confirmation=True,new_study_not_prior_gate_rescue=True,methods={m:fr.summary(rr) for m,rr in results.items()},comparisons={m:fr.paired_ci(results['routing'],results[m]) for m in ('baseline','prompt','generic','instruction_only')})
        a=report['methods']['routing'];report['primary_confirmation_pass']=a['pooled_problem_fpr']<=.10 and a['detection']>report['methods']['generic']['detection'] and report['comparisons']['generic'][0]>0
        report['state_carry_increment_confirmed']=a['pooled_problem_fpr']<=.10 and report['comparisons']['instruction_only'][0]>0
        report['scope']='Qwen2.5-0.5B arithmetic chain trajectories; detection before completion, not native clinical RTHD superiority or pre-error warning.'
        fr.save(OUT/'test_report.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','calibration','test'));args=p.parse_args()
    if args.mode=='freeze':freeze()
    else:evaluate(args.mode)
