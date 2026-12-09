"""Final declared development revision. Never reads sealed roles. No hyperparameter search."""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler

import bench_data as bd
import gate1
import final_revision_preflight as pf
import final_revision_calibration as cal
from rthd_propagation import rolling,token_targets,cosine,cusum

HERE=Path(__file__).resolve().parent
SEEDS=(7,42,137)
METHODS=('native','aligned','propagation','generic','cusum','prior_lr','prior_hgb','confidence','prior_conf')
COMPARATORS=('aligned','generic','cusum','native','prior_lr','prior_hgb','prior_conf')


def save(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(path)


def is_primary(r):return r['family']=='chain' and r['arm'] in ('clean','irrelevant')


def weights_for(rows):
    sizes=collections.Counter(r['group'] for r in rows)
    return {r['key']:1/sizes[r['group']] for r in rows}


def supervision(r,native=False):
    if native or (r['wrong'] and r['onset'] is None):return token_targets(r['n'],r['wrong'])
    y=np.zeros(r['n'],np.int64)
    if r['wrong']:y[r['onset']:]=1
    return y


def load_rows(run,layer):
    design,items=bd.load_items(run)
    recs=bd.load_outputs(run,'dev',purpose='final_development_revision',with_hidden=False)
    if len(recs)!=sum(i['role']=='dev' for i in items):raise ValueError('Development collection incomplete.')
    rows=[];feature_names=None
    for r in recs:
        _,npz=bd.out_paths(run,dict(role='dev',problem=r['problem'],arm=r['arm']))
        if r['token_spans'] is None:raise ValueError('Missing token spans; no silent exclusion.')
        with np.load(npz) as z:
            h=z['states'][:,design['hidden_layers'].index(layer)].astype(np.float32)
            confidence=np.column_stack([z[k] for k in ('p_max','entropy','margin')])
        spans=r['token_spans'];content=[i for i,(a,b) in enumerate(spans) if b>a]
        if not content or len(h)!=len(spans) or not np.isfinite(h).all():raise ValueError('Invalid capture.')
        values,mask,after=pf.features(r['text'],spans,h)
        gv,gm=pf.generic_features(h)
        names,prior=pf.prompt_features(r['problem'])
        if feature_names is None:feature_names=names
        if names!=feature_names:raise ValueError('Incompatible prompt feature schema.')
        ts=(r['token_states'] or {}).get('global')
        rows.append(dict(key=r['key'],group=r['arm']['group_id'],arm=r['arm']['arm'],family=r['problem']['family'],
                         n=len(h),end=content[-1],wrong=not(r['label']['complete'] and r['label']['final_state_correct']),
                         complete=r['label']['complete'],onset=None if ts is None else ts['onset_token'],
                         pool=rolling(h,8),prop=np.column_stack([values,mask.astype(np.float32)]),
                         generic=np.column_stack([gv,gm.astype(np.float32)]),confidence=confidence,prior=prior))
    primary=[r for r in rows if is_primary(r)]
    if len(primary)!=600 or len(set(r['group'] for r in primary))!=400:raise ValueError('Unexpected primary population.')
    ww=weights_for(primary)
    for r in rows:r['weight']=ww.get(r['key'],1.)
    return rows,feature_names


def partitions(rows,split_seed):
    primary=[r for r in rows if is_primary(r)]
    groups=sorted(set(r['group'] for r in primary))
    f=gate1.group_folds(groups,split_seed)
    conditional=sorted(set(r['group'] for r in rows if r['family']=='conditional'))
    other=gate1.group_folds(conditional,split_seed) if conditional else {}
    out=[]
    def counts(rs):
        return dict(trajectories=len(rs),groups=len(set(r['group'] for r in rs)),
                    correct=sum(not r['wrong'] for r in rs),incorrect=sum(r['wrong'] for r in rs),
                    paired_groups=sum(v==2 for v in collections.Counter(r['group'] for r in rs).values()))
    for fold in range(5):
        eligible=sorted(g for g in groups if f[g]!=fold)
        np.random.default_rng(split_seed*100+fold).shuffle(eligible)
        cg=set(eligible[:int(.30*len(eligible))]);fg=set(eligible)-cg
        tg={g for g in groups if f[g]==fold}
        fit=[r for r in primary if r['group'] in fg];cv=[r for r in primary if r['group'] in cg]
        test=[r for r in rows if (r['group'] in tg if r['family']=='chain' else other[r['group']]==fold)]
        actual=[r for r in test if is_primary(r)]
        for rr in (fit,cv,actual):
            if len(set(r['wrong'] for r in rr))!=2:raise ValueError('Partition lacks a verdict class: blocked without split search.')
        assert not(fg&cg or fg&tg or cg&tg)
        out.append((fit,cv,test,dict(fold=fold,fit_groups=sorted(fg),cal_groups=sorted(cg),test_groups=sorted(tg),
                                   counts=dict(fit=counts(fit),cal=counts(cv),test=counts(actual)))))
    return out


def network(dim,seed):
    import torch
    from torch import nn
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,2))


def state_hash(model):
    return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()


def batch_orders(n,seed):
    import torch
    g=torch.Generator().manual_seed(seed)
    return [torch.randperm(n,generator=g) for _ in range(3)]


def neural_input(r,method):
    extra=r['prop'] if method=='propagation' else r['generic'] if method=='generic' else np.zeros((r['n'],8),np.float32)
    return np.column_stack([r['pool'],extra])


def balanced_class_weights(y,w):
    counts=np.bincount(y,weights=w,minlength=2)
    if np.any(counts<=0):raise ValueError('Training lacks a weighted class.')
    return counts.sum()/(2*counts)


def train_neural(fit,evaluation,method,init_seed,batch_seed):
    import torch
    from torch.nn import functional as F
    x=np.concatenate([neural_input(r,method) for r in fit])
    y=np.concatenate([supervision(r,native=method=='native') for r in fit])
    sample=np.concatenate([np.full(r['n'],r['weight']/r['n'],np.float32) for r in fit])
    class_w=balanced_class_weights(y,sample).astype(np.float32)
    model=network(x.shape[1],init_seed);initial=state_hash(model)
    d=fit[0]['pool'].shape[1]
    mu=np.zeros(x.shape[1],np.float32);sd=np.ones(x.shape[1],np.float32)
    # Weighted fitting-only preprocessing for scalar/mask additions.
    mu[d:]=np.average(x[:,d:],axis=0,weights=sample)
    sd[d:]=np.maximum(np.sqrt(np.average((x[:,d:]-mu[d:])**2,axis=0,weights=sample)),1e-4)
    x=((x-mu)/sd).astype(np.float32)
    xt=torch.from_numpy(x);yt=torch.from_numpy(y);sw=torch.from_numpy(sample)
    cw=torch.from_numpy(class_w);opt=torch.optim.Adam(model.parameters(),lr=.001)
    orders=batch_orders(len(y),batch_seed)
    order_hash=hashlib.sha256(b''.join(o.numpy().tobytes() for o in orders)).hexdigest()
    losses=[]
    model.train()
    for order in orders:
        for ix in order.split(256):
            opt.zero_grad()
            loss=(F.cross_entropy(model(xt[ix]),yt[ix],weight=cw,reduction='none')*sw[ix]).sum()/sw[ix].sum()
            loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            loss=sum(float((F.cross_entropy(model(xt[ix]),yt[ix],weight=cw,reduction='none')*sw[ix]).sum())
                     for ix in torch.arange(len(y)).split(512))/float(sw.sum())
        losses.append(loss);model.train()
    model.eval()
    with torch.no_grad():
        scores=[torch.softmax(model(torch.from_numpy(((neural_input(r,method)-mu)/sd).astype(np.float32))),dim=1)[:,1].numpy()
                for r in evaluation]
    log=dict(method=method,init_seed=init_seed,batch_seed=batch_seed,initial_weights_sha256=initial,
             batch_orders_sha256=order_hash,class_weights=class_w.tolist(),training_losses=losses,
             fallback_trajectories=sum(r['wrong'] and r['onset'] is None for r in fit),n_fit=len(fit),
             mu=mu[d:].tolist(),sd=sd[d:].tolist())
    return scores,log


def lr_fit(x,y,weights,C):
    scaler=StandardScaler().fit(x,sample_weight=weights)
    cw=balanced_class_weights(y,weights)
    model=LogisticRegression(C=C,max_iter=3000,class_weight={0:float(cw[0]),1:float(cw[1])})
    model.fit(scaler.transform(x),y,sample_weight=weights)
    return scaler,model


def cheap_scores(fit,evaluation,method,seed):
    if method.startswith('prior_'):
        x=np.stack([r['prior'] for r in fit]);y=np.array([r['wrong'] for r in fit],int)
        ww=np.array([r['weight'] for r in fit])
        if method=='prior_hgb':
            cw=balanced_class_weights(y,ww)
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.1,
                                                  early_stopping=False,random_state=seed)
            model.fit(x,y,sample_weight=ww*cw[y])
            values=model.predict_proba(np.stack([r['prior'] for r in evaluation]))[:,1]
        else:
            scaler,model=lr_fit(x,y,ww,1.)
            values=model.predict_proba(scaler.transform(np.stack([r['prior'] for r in evaluation])))[:,1]
        return [np.full(r['n'],v) for r,v in zip(evaluation,values)]
    def inp(r):
        return r['confidence'] if method=='confidence' else np.column_stack([r['confidence'],np.tile(r['prior'],(r['n'],1))])
    x=np.concatenate([inp(r) for r in fit]);y=np.concatenate([supervision(r) for r in fit])
    ww=np.concatenate([np.full(r['n'],r['weight']/r['n']) for r in fit])
    scaler,model=lr_fit(x,y,ww,.01)
    return [model.predict_proba(scaler.transform(inp(r)))[:,1] for r in evaluation]


def trigger(risk,end,rule):
    if rule['no_alert']:return None
    for t in range(2,end+1):
        if min(risk[t-2:t+1])>rule['threshold']:return t
    return None


def output(r,risk,rule,seed):
    t=trigger(risk,r['end'],rule)
    if not np.isfinite(risk).all():raise ValueError('Nonfinite risk.')
    return {k:r[k] for k in ('key','group','family','arm','wrong','weight','complete','onset','end','n')}|dict(
        seed=seed,trigger=t,early=t is not None and t<r['end'],score=float(np.max(risk[:r['end']+1])))


def interval(k,n):
    if not n:return None
    return [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),1. if k==n else float(beta.ppf(.975,k+1,n-k))]


def summary(rows):
    if not rows:return dict(n=0)
    groups=collections.defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    ng=[rr for rr in groups.values() if any(not r['wrong'] for r in rr)]
    fa=sum(any(not r['wrong'] and r['trigger'] is not None for r in rr) for rr in ng)
    pos=[r for r in rows if r['wrong']];neg=[r for r in rows if not r['wrong']]
    positive_mass=sum(r['weight'] for r in pos)
    detection=sum(r['weight']*r['early'] for r in pos)/positive_mass if positive_mass else None
    truth=np.array([r['wrong'] for r in rows],int);scores=np.array([r['score'] for r in rows]);weights=np.array([r['weight'] for r in rows])
    known=[r for r in rows if r['onset'] is not None]
    return dict(n=len(rows),groups=len(groups),incorrect_trajectories=len(pos),positive_weight=positive_mass,
                detection=detection,negative_groups=len(ng),false_alarm_groups=fa,
                pooled_problem_fpr=fa/len(ng) if ng else None,pooled_fpr_ci95=interval(fa,len(ng)),
                trajectory_fpr=sum(r['trigger'] is not None for r in neg)/len(neg) if neg else None,
                trajectory_fpr_ci95=interval(sum(r['trigger'] is not None for r in neg),len(neg)),
                auroc=float(roc_auc_score(truth,scores,sample_weight=weights)) if len(set(truth))==2 else None,
                auprc=float(average_precision_score(truth,scores,sample_weight=weights)) if len(set(truth))==2 else None,
                known_onset=len(known),before_onset=sum(r['trigger'] is not None and r['trigger']<r['onset'] for r in known),
                after_onset_before_end=sum(r['early'] and r['trigger']>=r['onset'] for r in known),
                no_precompletion_alert=sum(not r['early'] for r in known),
                onset_unknown=sum(r['wrong'] and r['onset'] is None for r in rows),
                recovered_final_correct=sum(not r['wrong'] for r in known),
                mean_true_lead_among_alerted=float(np.mean([r['onset']-r['trigger'] for r in known if r['trigger'] is not None]))
                if any(r['trigger'] is not None for r in known) else None)


def paired_ci(aug,base,n=2000):
    def collect(rows):
        out=collections.defaultdict(lambda:[0.,0.])
        for r in rows:
            if r['wrong']:
                out[r['group']][0]+=r['weight']*r['early'];out[r['group']][1]+=r['weight']
        return out
    a,b=collect(aug),collect(base)
    if set(a)!=set(b):raise ValueError('Paired denominator mismatch.')
    ids=sorted(a);an=np.array([a[g][0] for g in ids]);bn=np.array([b[g][0] for g in ids]);den=np.array([a[g][1] for g in ids])
    rng=np.random.default_rng(0);draw=[]
    for _ in range(n):
        ix=rng.integers(0,len(ids),len(ids));draw.append(float((an[ix].sum()-bn[ix].sum())/den[ix].sum()))
    return [float(v) for v in np.quantile(draw,[.025,.975])]


def run_cv(rows,out,split_seed,init_base,diagnostic=False):
    out.mkdir()
    parts=partitions(rows,split_seed)
    save(out/'partitions.json',[p[3] for p in parts])  # All class/pair counts recorded before fitting.
    results={mode:{m:[] for m in METHODS} for mode in ('primary','conservative')}
    training=[];rules=[]
    for fold,(fit,cv,test,manifest) in enumerate(parts):
        if diagnostic:test=[r for r in test if is_primary(r)]
        evalrows=cv+test
        preds={};init_seed=init_base*100+fold;batch_seed=7000+fold
        hashes=[]
        for method in ('native','aligned','propagation','generic'):
            risk,log=train_neural(fit,evalrows+fit if method=='aligned' else evalrows,method,init_seed,batch_seed)
            if method=='aligned':fitted=risk[len(evalrows):]
            preds[method]=risk[:len(evalrows)];training.append(log);hashes.append((log['initial_weights_sha256'],log['batch_orders_sha256']))
        assert len(set(hashes))==1,'Initialization/batch control failed.'
        # CUSUM centering is fitted on final-correct fitting trajectories only.
        mu=float(np.average([float(s.mean()) for r,s in zip(fit,fitted) if not r['wrong']],
                            weights=[r['weight'] for r in fit if not r['wrong']]))
        preds['cusum']=[cusum(s,mu) for s in preds['aligned']]
        for method in ('prior_lr','prior_hgb','confidence','prior_conf'):
            preds[method]=cheap_scores(fit,evalrows,method,init_seed)
        foldrules=[]
        for method in METHODS:
            for mode in results:
                rule=cal.choose_threshold(cv,preds[method][:len(cv)],target=.08 if mode=='primary' else .10,
                                          conservative=mode=='conservative')
                row=dict(fold=fold,method=method,mode=mode,rule=rule,cusum_mu=mu if method=='cusum' else None)
                rules.append(row);foldrules.append(row)
                for r,s in zip(test,preds[method][len(cv):]):
                    results[mode][method].append(output(r,s,rule,split_seed))
        np.savez_compressed(out/f'risks_f{fold}.npz',**{f'{m}_{i}':s for m,ss in preds.items() for i,s in enumerate(ss)})
        save(out/f'risks_f{fold}_keys.json',[r['key'] for r in evalrows])
        save(out/'training.json',training);save(out/'rules.json',rules);save(out/'outcomes.json',results)
        print(f'{out.name}: fold {fold+1}/5 complete',flush=True)
    return results


def evaluate(runs):
    results={mode:{m:[] for m in METHODS} for mode in ('primary','conservative')}
    for result in runs:
        for mode in results:
            for m in METHODS:results[mode][m]+=result[mode][m]
    report=dict(methods={},comparisons={},confirmatory=False)
    for mode in results:
        report['methods'][mode]={}
        for method,rr in results[mode].items():
            report['methods'][mode][method]={
                'chain_combined':[summary([r for r in rr if r['seed']==seed and is_primary(r)]) for seed in SEEDS],
                'chain_complete_only':[summary([r for r in rr if r['seed']==seed and is_primary(r) and r['complete']]) for seed in SEEDS],
                'by_family_arm':{f'{family}/{arm}':[summary([r for r in rr if r['seed']==seed and r['family']==family and r['arm']==arm]) for seed in SEEDS]
                                 for family in ('chain','conditional') for arm in ('clean','irrelevant','decision_critical')}}
    primary=results['primary']
    augmented=[r for r in primary['propagation'] if is_primary(r)]
    for method in COMPARATORS:
        base=[r for r in primary[method] if is_primary(r)]
        diffs=[summary([r for r in augmented if r['seed']==s])['detection']-summary([r for r in base if r['seed']==s])['detection'] for s in SEEDS]
        ci=paired_ci(augmented,base)
        report['comparisons'][method]=dict(seed_differences=diffs,ci95=ci,positive_every_seed=all(d>0 for d in diffs),
                                          ci_lower_above_zero=ci[0]>0)
    fpr=[summary([r for r in augmented if r['seed']==s])['pooled_problem_fpr'] for s in SEEDS]
    report['augmented_fpr']=fpr
    report['development_support']=all(v<=.10 for v in fpr) and all(v['positive_every_seed'] and v['ci_lower_above_zero'] for v in report['comparisons'].values())
    report['stop_rule']='Freeze only if support passes. Otherwise stop development; no fourth revision.'
    return report


def adopt(out):
    names=('FINAL_DEVELOPMENT_PROTOCOL.md','final_development_run.py','final_revision_calibration.py',
           'final_revision_preflight.py','rthd_propagation.py','gate1.py','bench_data.py','multistep_bench.py')
    save(out/'adoption.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                                 context='Final development revision informed by two previous development analyses; no sealed outcomes',
                                 hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=HERE/'bench_runs/v3L1_greedy')
    args=ap.parse_args();out=args.run/'final_development'
    if out.exists():raise SystemExit('Preserve existing final run. Do not overwrite/refit without a documented software defect.')
    out.mkdir();adopt(out)
    save(out/'status.json',dict(status='running',sealed_roles_opened=False))
    primary_results=[]
    for layer in (18,12):
        audit=pf.audit(args.run,layer);save(out/f'feature_audit_L{layer}.json',audit)
        if not audit['availability_gate_passed']:raise ValueError('Feature availability gate failed; blocked before fitting.')
        rows,names=load_rows(args.run,layer);save(out/'prompt_features.json',names)
        lruns=[]
        for seed in SEEDS:
            lruns.append(run_cv(rows,out/f'L{layer}_s{seed}_i{seed}',seed,seed))
        report=evaluate(lruns);save(out/f'report_L{layer}.json',report)
        if layer==18:
            primary_results=lruns
            for split,init in ((7,42),(7,137),(42,7),(137,7)):
                diag=run_cv(rows,out/f'diagnostic_L18_s{split}_i{init}',split,init,diagnostic=True)
                save(out/f'diagnostic_s{split}_i{init}.json',{m:summary([r for r in diag['primary'][m] if is_primary(r)]) for m in METHODS})
        del rows
    report=json.loads((out/'report_L18.json').read_text())
    save(out/'status.json',dict(status='complete',development_support=report['development_support'],
                               next_action='freeze_for_confirmation' if report['development_support'] else 'stop_and_write_up',
                               sealed_roles_opened=False))
    print(json.dumps(dict(development_support=report['development_support'],comparisons=report['comparisons'],
                          augmented_fpr=report['augmented_fpr']),indent=2),flush=True)


if __name__=='__main__':main()
