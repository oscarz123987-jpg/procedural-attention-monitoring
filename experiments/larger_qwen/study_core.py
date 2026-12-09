"""Pure data, labeling, source-verifier and statistics helpers. No model imports."""
import collections,hashlib,json,re
from pathlib import Path
import numpy as np
from procedural_monitor.monitoring import trigger,hybrid_trigger
from procedural_monitor.metrics import summary,weighted_auroc
from procedural_monitor.operation_checker import alerts
import multistep_bench as mb

PHASES={'pilot':0,'development':1,'calibration':2,'test':3}
def source_items(phase,length,groups):
    cfg=dict(mb.DEFAULT_CONFIG,n_steps=length);out=[]
    for i in range(groups):
        seed=930000000+PHASES[phase]*1000000+length*1000+i
        problem=mb.make_problem('chain',seed,cfg,'dev' if phase in ['pilot','development'] else phase)
        for arm in mb.make_arms(problem,cfg,fmt='equation_cmp_example'):
            if arm['arm'] in ['clean','irrelevant']:
                signature=hashlib.sha256(json.dumps({'start':problem['start'],'steps':problem['steps']},sort_keys=True).encode()).hexdigest()
                out.append(dict(key=f'{phase}/{arm["arm"]}/{problem["group_id"]}',group=problem['group_id'],problem=problem,arm=arm,signature=signature,phase=phase))
    return out

def exact_label(q,text,spans):
    lab=mb.label(q['problem'],q['arm'],text);wrong=not(lab['complete'] and lab['final_state_correct']);ts=mb.token_states(lab,spans,target='global');onset=ts['onset_token'] if ts else None;y=np.zeros(len(spans),np.int64)
    if wrong:y[onset if onset is not None else max(0,len(spans)-13):]=1
    return lab,wrong,onset,y

def source_risks(problem,text,spans):
    """At predictor index t, inspect only already emitted tokens <t."""
    op=np.zeros(len(spans),float);numeric=np.zeros(len(spans),float);truth={};value=problem['start']
    for step,operation in enumerate(problem['steps'],1):value=mb.apply_op(operation,value);truth[step]=value
    expression=re.compile(r'([+-]?\d+)\s*([+*x×-])\s*([+-]?\d+)\s*=\s*([+-]?\d+)(?=\s)')
    for t in range(1,len(spans)):
        prefix=text[:spans[t-1][1]];op[t]=bool(alerts(problem['steps'],prefix));bad=False
        for line in re.finditer(r'(?m)^Step\s+(\d+):[^\n]*(?:\n|$)',prefix):
            step=int(line[1]);m=expression.search(line[0])
            if m and step in truth and int(m[4])!=truth[step]:bad=True
        numeric[t]=bad
    return op,numeric

def cheap_features(base,text,spans,prompt_length,nsteps):
    a=np.asarray(base,np.float32);extra=[]
    for t in range(len(spans)):
        prefix=text[:spans[t-1][1]] if t else '';found=re.findall(r'(?m)^Step\s+(\d+):',prefix);step=int(found[-1]) if found else 1
        extra.append([np.log1p(t),np.log1p(prompt_length),step/5,nsteps/5])
    return np.column_stack([a,np.asarray(extra,np.float32)])

def window_features(x,y=None):
    if len(x)<8:return np.zeros((0,x.shape[1]),np.float32),np.zeros(0,np.int64)
    c=np.cumsum(x,0,dtype=np.float64);out=(c[7:]-np.concatenate([np.zeros_like(c[:1]),c[:-8]],0))/8
    # Upstream labels1=correct,0=error and uses min-pooling. Inverting yields max(error).
    labels=np.array([max(y[t-7:t+1]) for t in range(7,len(y))],np.int64) if y is not None else None
    return out.astype(np.float32),labels

def metrics(rows):
    out=summary(rows);out['auroc']=weighted_auroc(rows)
    from scipy.stats import beta
    n=out['negative_groups'];k=out['false_alarm_groups']
    out['group_fpr_ci95']=[0. if k==0 else float(beta.ppf(.025,k,n-k+1)),1. if k==n else float(beta.ppf(.975,k+1,n-k))] if n else None
    return out

def outcome(record,risk,rule,deterministic=False):
    if deterministic:t=next((i for i in range(record['end']+1) if risk[i]>.5),None)
    else:t=trigger(risk,record['end'],rule)
    return dict(key=record['key'],group=record['group'],wrong=record['wrong'],complete=record['complete'],onset=record['onset'],end=record['end'],weight=.5,trigger=t,early=t is not None and t<record['end'],score=float(np.max(risk[:record['end']+1])))

def bootstrap_contrast(a,b,draws=50000,family=54):
    aa={r['key']:r for r in a};bb={r['key']:r for r in b}
    if set(aa)!=set(bb):raise ValueError('Paired key mismatch')
    groups=collections.defaultdict(lambda:np.zeros(6))
    # Group-level FA requires OR within each correct subgroup, not a sum of arms.
    for k,r in aa.items():
        s=bb[k]
        if (r['group'],r['wrong'])!=(s['group'],s['wrong']):raise ValueError('Paired group/label mismatch')
        v=groups[r['group']]
        if r['wrong']:v[0]+=r['weight']*r['early'];v[1]+=r['weight']*s['early'];v[2]+=r['weight']
        else:v[3]=max(v[3],r['trigger'] is not None);v[4]=max(v[4],s['trigger'] is not None);v[5]=1
    x=np.array([groups[g] for g in sorted(groups)]);rng=np.random.default_rng(20261206);td=[];fd=[]
    for start in range(0,draws,1000):
        ix=rng.integers(0,len(x),size=(min(1000,draws-start),len(x)));v=x[ix].sum(1);good=(v[:,2]>0)&(v[:,5]>0);td.extend(((v[good,0]-v[good,1])/v[good,2]).tolist());fd.extend(((v[good,3]-v[good,4])/v[good,5]).tolist())
    if not td:return dict(available=False)
    alpha=.05/family;return dict(available=True,catch_difference_ci95=np.quantile(td,[.025,.975]).tolist(),catch_difference_simultaneous=np.quantile(td,[alpha/2,1-alpha/2]).tolist(),fpr_difference_ci95=np.quantile(fd,[.025,.975]).tolist(),fpr_difference_simultaneous=np.quantile(fd,[alpha/2,1-alpha/2]).tolist(),family_upper_bound=family,draws=draws)
