"""No fitting: causal candidate features and prompt-only baseline for final revision review."""
import json
from pathlib import Path
import numpy as np
import bench_data as bd
import multistep_bench as mb
from rthd_propagation import rolling, cosine
from gate1 import STEP_HEAD

NAMES=('within_step_displacement','history8_step_displacement','within_step_direction_persistence','previous_step_carryover')


def features(text,spans,states):
    states=np.asarray(states,np.float32)
    means=rolling(states,8)
    values=np.zeros((len(states),4),np.float32)
    mask=np.zeros((len(states),4),bool)
    after_first=np.zeros(len(states),bool)
    anchor=0;last_end=-1;previous=None;initial=states[0]
    for t,(a,_) in enumerate(spans):
        prefix=text[:a];pos=0
        for line in prefix.splitlines(keepends=True):
            end=pos+len(line)
            if end>last_end and line.endswith(('\n','\r')) and STEP_HEAD.match(line):
                ix=[j for j,(u,v) in enumerate(spans[:t]) if u>=pos and v<=end and v>u]
                if ix:
                    previous=states[ix].mean(0);anchor=t;last_end=end
            pos=end
        after_first[t]=previous is not None
        scale=max(float(np.linalg.norm(states[anchor])),1e-8)
        delta=states[t]-states[anchor]
        values[t,0]=np.linalg.norm(delta)/scale
        values[t,1]=np.linalg.norm(means[t]-states[anchor])/scale
        mask[t,:2]=True
        if t>anchor:
            old=states[t-1]-states[anchor]
            if np.linalg.norm(delta)>1e-8 and np.linalg.norm(old)>1e-8:
                values[t,2]=cosine(delta,old);mask[t,2]=True
        if previous is not None:
            left=means[t]-initial;right=previous-initial
            if np.linalg.norm(left)>1e-8 and np.linalg.norm(right)>1e-8:
                values[t,3]=cosine(left,right);mask[t,3]=True
    return values,mask,after_first


def generic_features(states):
    states=np.asarray(states,np.float32);means=rolling(states,8)
    values=np.zeros((len(states),4),np.float32);mask=np.zeros_like(values,bool)
    for t in range(len(states)):
        values[t,0]=np.linalg.norm(states[t]-means[t])/max(float(np.linalg.norm(means[t])),1e-8)
        values[t,1]=np.linalg.norm(means[t]-states[0])
        mask[t,:2]=True
        if t>1:
            a=states[t]-states[t-1];b=states[t-1]-states[t-2]
            if np.linalg.norm(a)>1e-8 and np.linalg.norm(b)>1e-8:
                values[t,2]=cosine(a,b);mask[t,2]=True
        if t>0:
            a=means[t]-states[0];b=means[t-1]-states[0]
            if np.linalg.norm(a)>1e-8 and np.linalg.norm(b)>1e-8:
                values[t,3]=cosine(a,b);mask[t,3]=True
    return values,mask


def prompt_features(problem):
    """Explicit oracle-strength prompt prior. Does not inspect generated output."""
    before=mb.true_states(problem)
    names=['family_chain','family_conditional','n_steps','n_conditional','start','mean_true_magnitude','max_true_magnitude']
    values=[float(problem['family']=='chain'),float(problem['family']=='conditional'),len(problem['steps']),
            sum(o['kind']=='cond' for o in problem['steps']),problem['start'],
            np.mean([abs(s['v']) for s in before]),max(abs(s['v']) for s in before)]
    for k,op in enumerate(problem['steps']):
        cond=op['kind']=='cond';v=before[k]['v']
        chosen=op['if_gt'] if cond and v>op['threshold'] else op['else'] if cond else op
        rel,threshold=mb.cond_relation(op) if cond else ('>',0)
        additions=dict(position=k+1,is_cond=int(cond),sym_add=int(chosen['kind']=='add'),
                       sym_sub=int(chosen['kind']=='sub'),sym_mul=int(chosen['kind']=='mul'),
                       operand=chosen['arg'],true_input=v,phrasing_le=int(cond and rel=='<='),
                       comparison_true=int(cond and mb.relation_true(v,rel,threshold)))
        for name,value in additions.items():names.append(f'step{k+1}_{name}');values.append(value)
    for kind in ('add','sub','mul'):
        names.append(f'n_{kind}')
        values.append(sum(op['kind']==kind for op in problem['steps']))
    return names,np.asarray(values,np.float32)


def audit(run,layer=18):
    design,items=bd.load_items(run)
    recs=bd.load_outputs(run,'dev',purpose='final_revision_prefit_availability',with_hidden=False)
    if len(recs)!=sum(i['role']=='dev' for i in items):raise ValueError('Development incomplete.')
    groups={};allvalues=[];allmask=[];allafter=[];counts={}
    for r in recs:
        if r['arm']['arm'] not in ('clean','irrelevant'):continue
        _,path=bd.out_paths(run,dict(role='dev',problem=r['problem'],arm=r['arm']))
        with np.load(path) as z:states=z['states'][:,design['hidden_layers'].index(layer)].astype(np.float32)
        spans=r['token_spans']
        if spans is None:raise ValueError('Missing token spans.')
        x,m,a=features(r['text'],spans,states)
        content=[i for i,(u,v) in enumerate(spans) if v>u];end=content[-1] if content else 0
        key=f"{r['problem']['family']}/{'complete' if r['label']['complete'] else 'incomplete'}"
        groups.setdefault(key,[]).append((x[:end],m[:end],a[:end]))
        if r['problem']['family']=='chain':
            allvalues.append(x[:end]);allmask.append(m[:end]);allafter.append(a[:end])
            arm=r['arm']['arm'];counts[arm]=counts.get(arm,0)+1
    def summarize(parts):
        x=np.concatenate([r[0] for r in parts]);m=np.concatenate([r[1] for r in parts]);a=np.concatenate([r[2] for r in parts])
        return dict(n_trajectories=len(parts),tokens=len(x),features={name:dict(available=float(m[:,j].mean()),
                    available_after_first_step=float(m[a,j].mean()) if a.any() else None,
                    nonzero=float((np.abs(x[:,j])>1e-8).mean())) for j,name in enumerate(NAMES)})
    primary=summarize(list(zip(allvalues,allmask,allafter)))
    xx=np.concatenate(allvalues)
    duplicate_pairs=[(NAMES[i],NAMES[j]) for i in range(4) for j in range(i+1,4) if np.allclose(xx[:,i],xx[:,j])]
    passed=not duplicate_pairs and all(v['available']>=.25 and v['available_after_first_step']>=.80 and v['nonzero']>0
                                    for v in primary['features'].values())
    return dict(layer=layer,development_only=True,no_fitting=True,primary_counts=counts,
                primary=primary,strata={k:summarize(v) for k,v in groups.items()},
                duplicate_pairs=duplicate_pairs,availability_gate_passed=passed)


if __name__=='__main__':
    root=Path(__file__).resolve().parent/'bench_runs/v3L1_greedy'
    result=audit(root)
    (root/'final_revision_feature_preflight.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
