"""Declared development-only RTHD-A propagation experiment. See PROPAGATION_PROTOCOL.md."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bench_data as bd
import gate1

HERE = Path(__file__).resolve().parent
SEEDS = (7, 42, 137)
CAPS = (.05, .10, .20)
MODELS = ('rthda', 'long_history', 'propagation', 'confidence', 'prior',
          'prior_conf', 'prior_conf_prop', 'cusum')


def rolling(x, width):
    x = np.asarray(x, np.float32)
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    out = np.empty_like(x)
    for t in range(len(x)):
        a = max(0, t-width+1)
        out[t] = (cs[t]-(cs[a-1] if a else 0))/(t-a+1)
    return out


def cosine(a, b):
    return float(np.dot(a,b)/max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1e-8))


def geometry(text, spans, states):
    """Only prefixes visible before each predictor token define completed step centroids."""
    out = np.zeros((len(states), 6), np.float32)
    for t, (a, _) in enumerate(spans):
        prefix = text[:a]
        centroids = []
        pos = 0
        for line in prefix.splitlines(keepends=True):
            end = pos+len(line)
            if line.endswith(('\n','\r')) and gate1.STEP_HEAD.match(line):
                ix = [j for j,(u,v) in enumerate(spans[:t]) if u>=pos and v<=end and v>u]
                if ix:
                    centroids.append(states[ix].mean(0))
            pos = end
        if not centroids:
            continue
        out[t,4] = len(centroids)
        out[t,5] = np.linalg.norm(states[t]-centroids[-1])
        if len(centroids)>=2:
            delta = centroids[-1]-centroids[-2]
            out[t,0] = np.linalg.norm(delta)
            out[t,1] = 1-cosine(centroids[-1],centroids[-2])
            out[t,3] = np.linalg.norm(centroids[-1]-centroids[0])
            if len(centroids)>=3:
                out[t,2] = cosine(delta,centroids[-2]-centroids[-3])
    return out


def generic_history(states, text, spans):
    out = np.zeros((len(states),6),np.float32)
    means = rolling(states,32)
    cumulative = rolling(states,len(states))
    for t in range(len(states)):
        out[t] = [np.linalg.norm(states[t]-means[t]),
                  1-cosine(states[t],means[t]),
                  cosine(states[t]-states[t-1],states[t-1]-states[t-2]) if t>1 else 0,
                  np.linalg.norm(states[t]-cumulative[t]),
                  sum(bool(gate1.STEP_HEAD.match(s)) for s in text[:spans[t][0]].splitlines(keepends=True)
                      if s.endswith(('\n','\r'))), np.linalg.norm(states[t]-states[0])]
    return out


def token_targets(n, wrong):
    y = np.zeros(n,np.int64)
    if wrong:y[max(0,n-13):]=1
    return y


def prior(problem):
    ops=[]
    for op in problem['steps']:
        ops += [op['if_gt'],op['else']] if op['kind']=='cond' else [op]
    return np.array([len(problem['steps']),sum(o['kind']=='cond' for o in problem['steps'])/len(problem['steps']),
                     *[sum(o['kind']==kind for o in ops) for kind in ('add','sub','mul')],
                     np.mean([abs(o['arg']) for o in ops])],np.float32)


def load_dev(run, layer):
    design,items=bd.load_items(run)
    recs=bd.load_outputs(run,'dev',purpose='revised_rthda_propagation',with_hidden=False)
    planned=sum(i['role']=='dev' for i in items)
    if len(recs)!=planned:raise ValueError('Development collection incomplete.')
    clean_count=sum(r['arm']['arm']=='clean' for r in recs)
    if clean_count!=800:raise ValueError('Expected 800 clean development trajectories.')
    idx=design['hidden_layers'].index(layer)
    rows=[]
    for r in recs:
        _,npz=bd.out_paths(run,dict(role='dev',problem=r['problem'],arm=r['arm']))
        if r['token_spans'] is None:raise ValueError('Missing spans: cannot silently exclude a trajectory.')
        with np.load(npz) as z:
            states=z['states'][:,idx].astype(np.float32)
            stats=np.column_stack([z[k] for k in ('p_max','entropy','margin')])
        spans=r['token_spans']
        if len(states)!=len(spans) or not np.isfinite(states).all():raise ValueError('Invalid capture.')
        n=len(states)
        # Content end excludes EOS and other zero-width special tokens.
        content=[i for i,(a,b) in enumerate(spans) if b>a]
        end=content[-1] if content else 0
        wrong=not (r['label']['complete'] and r['label']['final_state_correct'])
        ts=(r['token_states'] or {}).get('global')
        badstep=next((s for s in r['label']['steps'] if s['cls'] in ('new_error','propagated_error')),None)
        verifier=None
        if badstep is not None:
            # Verification can occur only after the full written integer is visible.
            verifier=next((i for i,(a,b) in enumerate(spans) if a>=badstep['span'][1]),end)
        elif wrong:
            verifier=end  # Missing output can be diagnosed at termination, not beforehand.
        rows.append(dict(key=r['key'],group=r['arm']['group_id'],arm=r['arm']['arm'],
                         family=r['problem']['family'],wrong=wrong,complete=r['label']['complete'],
                         onset=None if ts is None else ts['onset_token'],end=end,n=n,verifier=verifier,
                         pool8=rolling(states,8),pool32=rolling(states,32),
                         prop=geometry(r['text'],spans,states),generic=generic_history(states,r['text'],spans),
                         confidence=stats,prior=prior(r['problem']),labels=token_targets(n,wrong)))
    return rows


def model_input(r,method):
    if method=='rthda':return r['pool8']
    if method=='long_history':return np.column_stack([r['pool32'],r['generic']])
    if method=='propagation':return np.column_stack([r['pool8'],r['prop']])
    if method=='confidence':return r['confidence']
    x=np.column_stack([np.tile(r['prior'],(r['n'],1)),r['confidence']])
    return np.column_stack([x,r['prop']]) if method=='prior_conf_prop' else x


def fit_predict(train, evaluation, method, seed):
    if method=='prior':
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=seed)
        model.fit(np.stack([r['prior'] for r in train]),[r['wrong'] for r in train])
        return [np.full(r['n'],model.predict_proba(r['prior'][None])[0,1]) for r in evaluation]
    X=np.concatenate([model_input(r,method) for r in train])
    y=np.concatenate([r['labels'] for r in train])
    if len(np.unique(y))<2:raise ValueError('Training lacks a class.')
    if method in ('confidence','prior_conf','prior_conf_prop'):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=2000,class_weight='balanced'))
        model.fit(X,y)
        return [model.predict_proba(model_input(r,method))[:,1] for r in evaluation]
    import torch
    from torch import nn
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(X.shape[1],64),nn.ReLU(),nn.Linear(64,2))
    # Only appended scalar summaries are standardized; pooled states retain upstream units.
    d=train[0]['pool8'].shape[1]
    mu=np.zeros(X.shape[1],np.float32);sd=np.ones(X.shape[1],np.float32)
    if X.shape[1]>d:
        mu[d:]=X[:,d:].mean(0);sd[d:]=np.maximum(X[:,d:].std(0),1e-4)
    X=(X-mu)/sd
    xt=torch.from_numpy(X);yt=torch.from_numpy(y)
    counts=np.bincount(y,minlength=2)
    weights=torch.tensor(len(y)/(2*counts),dtype=torch.float32)
    loss=nn.CrossEntropyLoss(weight=weights)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    model.train()
    for epoch in range(3):
        total=0
        for ix in torch.randperm(len(y)).split(256):
            optimizer.zero_grad();value=loss(model(xt[ix]),yt[ix]);value.backward();optimizer.step()
            total+=float(value.detach())*len(ix)
        print(f'  {method} epoch {epoch+1}: training loss {total/len(y):.4f}',flush=True)
    model.eval()
    with torch.no_grad():
        return [torch.softmax(model(torch.from_numpy(((model_input(r,method)-mu)/sd).astype(np.float32))),1)[:,1].numpy()
                for r in evaluation]


def cusum(risk,mu):
    s=0.;out=[]
    for value in risk:
        s=max(0.,s+float(value)-mu-.05)
        out.append(1-np.exp(-s))
    return np.array(out)


def evidence(risk,w,p,m):
    smooth=rolling(risk,w)
    out=np.full(len(risk),-np.inf)
    for t in range(m+p-1,len(risk)):
        out[t]=np.min(smooth[t-p+1:t+1])
    return out


def trigger(risk,rule):
    if rule is None:return None
    strength=evidence(risk,rule['w'],rule['p'],rule['m'])
    hits=np.flatnonzero(strength>rule['theta'])
    return int(hits[0]) if len(hits) else None


def calibrate(rows,risks,cap):
    wrong=np.array([r['wrong'] for r in rows],bool)
    if wrong.all() or not wrong.any():raise ValueError('Inner calibration lacks either class.')
    best=None;rank=(0.,0.)
    theta=np.arange(.50,1.,.01)
    for w,p,m in itertools.product((1,3,5),(1,2,3,5),(0,4,8)):
        seq=[evidence(s,w,p,m) for s in risks]
        allmax=np.array([np.max(s) if len(s) else -np.inf for s in seq])
        earlymax=np.array([np.max(s[:r['end']]) if r['end']>0 else -np.inf for r,s in zip(rows,seq)])
        fps=(allmax[~wrong,None]>theta).mean(0)
        detects=(earlymax[wrong,None]>theta).mean(0)
        for j in np.flatnonzero(fps<=cap):
            candidate=(float(detects[j]),-float(fps[j]))
            if candidate>rank:
                rank=candidate;best=dict(w=w,p=p,m=m,theta=float(theta[j]))
    return best


def outcome(r,risk,rule):
    t=trigger(risk,rule)
    return dict(key=r['key'],group=r['group'],arm=r['arm'],family=r['family'],wrong=r['wrong'],
                complete=r['complete'],onset=r['onset'],end=r['end'],n=r['n'],trigger=t,
                score=float(np.max(risk)),early=t is not None and t<r['end'],
                before_onset=None if r['onset'] is None else t is not None and t<r['onset'])


def summarize(rows):
    if not rows:return dict(n=0)
    wrong=np.array([r['wrong'] for r in rows]);score=np.array([r['score'] for r in rows])
    def mean(values):return float(np.mean(values)) if values else None
    positives=[r for r in rows if r['wrong']];negatives=[r for r in rows if not r['wrong']]
    known=[r for r in rows if r['onset'] is not None]
    pre=[r for r in rows if r['early']]
    return dict(n=len(rows),incorrect=int(wrong.sum()),prevalence=float(wrong.mean()),
                detection_before_end=mean([r['early'] for r in positives]),
                fpr=mean([r['trigger'] is not None for r in negatives]),
                auroc=float(roc_auc_score(wrong,score)) if len(set(wrong))==2 else None,
                auprc=float(average_precision_score(wrong,score)) if len(set(wrong))==2 else None,
                edr={str(k):mean([r['trigger'] is not None and r['trigger']<max(0,r['n']-3)+k for r in positives])
                     for k in (5,10,20,50)},
                known_onset=len(known),before_true_onset=sum(r['before_onset'] for r in known),
                after_onset_before_end=sum(r['early'] and r['trigger']>=r['onset'] for r in known),
                no_precompletion_alert=sum(not r['early'] for r in known),
                unknown_onset=sum(r['onset'] is None for r in positives),
                recovered_final_correct=sum(not r['wrong'] for r in known),
                mean_true_lead_among_alerted=mean([r['onset']-r['trigger'] for r in known if r['trigger'] is not None]),
                mean_completion_lead_among_precompletion=mean([r['end']-r['trigger'] for r in pre]))


def paired_interval(a,b,n=2000):
    # Average seed-specific per-problem outcomes before sampling independent problems.
    groups=sorted(set(r['group'] for r in a if r['wrong']))
    lookup=lambda rows:{g:np.mean([r['early'] for r in rows if r['wrong'] and r['group']==g]) for g in groups}
    aa,bb=lookup(a),lookup(b);delta=np.array([aa[g]-bb[g] for g in groups])
    rng=np.random.default_rng(0)
    draws=[rng.choice(delta,len(delta)).mean() for _ in range(n)]
    return [float(v) for v in np.quantile(draws,[.025,.975])]


def run_experiment(rows,out,layer):
    results={str(c):{m:[] for m in MODELS} for c in CAPS}
    rules=[]
    clean=[r for r in rows if r['arm']=='clean']
    groups=[r['group'] for r in clean]
    for seed in SEEDS:
        folds=gate1.group_folds(groups,seed)
        for fold in range(5):
            candidates=sorted(g for g in set(groups) if folds[g]!=fold)
            rng=np.random.default_rng(seed*100+fold);rng.shuffle(candidates)
            calgroups=set(candidates[:max(1,len(candidates)//5)])
            train=[r for r in clean if folds[r['group']]!=fold and r['group'] not in calgroups]
            cal=[r for r in clean if r['group'] in calgroups]
            test=[r for r in rows if folds[r['group']]==fold]
            assert not set(r['group'] for r in train)&set(r['group'] for r in cal+test)
            assert not calgroups&set(r['group'] for r in test)
            evalrows=cal+test;pred={}
            for method in MODELS:
                if method=='cusum':
                    mu=float(np.mean(np.concatenate([s for r,s in zip(cal,pred['rthda'][:len(cal)]) if not r['wrong']])))
                    pred[method]=[cusum(s,mu) for s in pred['rthda']]
                else:pred[method]=fit_predict(train,evalrows,method,seed*100+fold)
                for cap in CAPS:
                    rule=calibrate(cal,pred[method][:len(cal)],cap)
                    rules.append(dict(seed=seed,fold=fold,method=method,cap=cap,rule=rule,
                                      fit_groups=sorted(set(r['group'] for r in train)),cal_groups=sorted(calgroups),
                                      test_groups=sorted(set(r['group'] for r in test))))
                    for r,risk in zip(test,pred[method][len(cal):]):
                        entry=outcome(r,risk,rule);entry.update(seed=seed,fold=fold)
                        results[str(cap)][method].append(entry)
            # Save development-only risk sequences for auditable replay without refitting.
            np.savez_compressed(out/f'risks_s{seed}_f{fold}.npz',
                                **{f'{m}_{i}':s for m,ss in pred.items() for i,s in enumerate(ss)})
            (out/f'risks_s{seed}_f{fold}_keys.json').write_text(json.dumps([r['key'] for r in evalrows]))
            (out/'rules.json').write_text(json.dumps(rules,indent=2))
            (out/'outcomes.json').write_text(json.dumps(results))
            print(f'seed {seed} fold {fold+1}/5 finished',flush=True)
    report=dict(layer=layer,population='clean primary; other arms separate',seeds=list(SEEDS),
                development_only=True,primary_cap=.10,methods={},comparisons={})
    reference=[]
    for r in rows:
        v=outcome(r,np.zeros(r['n']),None)
        v.update(trigger=r['verifier'],early=r['verifier'] is not None and r['verifier']<r['end'],
                 before_onset=None if r['onset'] is None else r['verifier'] is not None and r['verifier']<r['onset'])
        reference.append(v)
    report['text_verifier_reference']={arm:summarize([r for r in reference if r['arm']==arm])
                                       for arm in ('clean','irrelevant','decision_critical')}
    report['text_verifier_note']='Frozen result-label checker, fires only after the full erroneous integer is visible; recovery can produce final-target false positives. Not a learned detector or universal ceiling.'
    for cap,methods in results.items():
        report['methods'][cap]={}
        for m,data in methods.items():
            report['methods'][cap][m]={arm:{'per_seed':[summarize([r for r in data if r['arm']==arm and r['seed']==s]) for s in SEEDS],
                                          'complete_only_per_seed':[summarize([r for r in data if r['arm']==arm and r['seed']==s and r['complete']]) for s in SEEDS],
                                          'by_family_per_seed':{f:[summarize([r for r in data if r['arm']==arm and r['seed']==s and r['family']==f]) for s in SEEDS] for f in ('chain','conditional')}}
                                     for arm in ('clean','irrelevant','decision_critical')}
    primary=results['0.1']
    augmented=[r for r in primary['propagation'] if r['arm']=='clean']
    for method in ('rthda','long_history','cusum','prior','prior_conf','prior_conf_prop'):
        base=[r for r in primary[method] if r['arm']=='clean']
        diffs=[summarize([r for r in augmented if r['seed']==s])['detection_before_end']-
               summarize([r for r in base if r['seed']==s])['detection_before_end'] for s in SEEDS]
        ci=paired_interval(augmented,base)
        report['comparisons'][method]=dict(seed_differences=diffs,ci95=ci,
                                          positive_every_seed=all(d>0 for d in diffs),ci_lower_above_zero=ci[0]>0)
    fpr_ok=all(summarize([r for r in augmented if r['seed']==s])['fpr']<=.10 for s in SEEDS)
    report['outer_fpr_cap_met_every_seed']=fpr_ok
    report['development_support']=fpr_ok and all(report['comparisons'][m]['positive_every_seed'] and
                                                 report['comparisons'][m]['ci_lower_above_zero']
                                                 for m in ('rthda','long_history','cusum'))
    report['confirmatory_claim']=False
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=HERE/'bench_runs/v3L1_greedy')
    ap.add_argument('--layer',type=int,choices=(18,12),default=18)
    a=ap.parse_args()
    out=a.run/f'rthda_propagation_L{a.layer}'
    if out.exists():raise SystemExit('Output directory exists; preserve this experiment instead of overwriting it.')
    out.mkdir()
    entry=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),layer=a.layer,
               context='revised experiment after Gate 1 failure; development data only',
               hashes={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
                       ('rthd_propagation.py','PROPAGATION_PROTOCOL.md','gate1.py','bench_data.py',
                        'rthd_upstream_audit/run_pipeline.py','rthd_upstream_audit/run_cusum.py')})
    (out/'adoption.json').write_text(json.dumps(entry,indent=2))
    rows=load_dev(a.run,a.layer)
    report=run_experiment(rows,out,a.layer)
    print(json.dumps({'development_support':report['development_support'],'comparisons':report['comparisons']},indent=2))


if __name__=='__main__':main()
