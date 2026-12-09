"""Declared within-problem intervention-response pilot. Development only."""
import collections,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
import bench_data as bd
import temporal_experiment as t
import final_development_run as fr
import final_revision_calibration as cal
from rthd_propagation import rolling
from temporal_experiment_data import RUN

METHODS=('baseline','generic','nuisance','paired')

class Branch(nn.Module):
    def __init__(self,d):
        super().__init__();self.project=nn.Linear(d,32);self.head=nn.Linear(32,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return self.head(torch.tanh(self.project(x))).squeeze(-1)

def landmarks(record):
    spans=record['token_spans'];text=record['text'];out=[]
    for step in record['label']['steps']:
        if step['cls'] not in t.CLASSES:continue
        end=step['span'][1];nl=text.find('\n',end);end=nl+1 if nl>=0 else len(text)
        ix=next((i for i in range(1,len(spans)) if spans[i-1][1]>=end),None)
        if ix is not None:out.append(dict(step=step['step'],index=ix,wrong=step['written']!=step['truth'],written=step['written']))
    return out

def load(seed):
    records=bd.load_outputs(RUN,'dev',purpose='paired_response_pilot')
    if len(records)!=720:raise ValueError('Incomplete development.')
    models=[]
    for fold in range(5):
        model=t.init_model(2688,'aligned',seed*100+fold)
        path=RUN/f'residual_diagnostic/baseline_s{seed}_f{fold}.pt'
        model.load_state_dict(torch.load(path,weights_only=True));models.append(model.eval())
    rows=[]
    for q in records:
        _,p=bd.out_paths(RUN,dict(role='dev',problem=q['problem'],arm=q['arm']))
        with np.load(p) as z:h=z['states'].astype(np.float32)
        n=len(h);spans=q['token_spans'];lm=landmarks(q)
        v=h/np.maximum(np.linalg.norm(h,axis=2,keepdims=True),1e-8)
        features=np.concatenate([v.reshape(n,-1),(v-v[0]).reshape(n,-1)],axis=1)
        x=features[[s['index'] for s in lm]] if lm else np.zeros((0,5376),np.float32)
        pool=torch.from_numpy(rolling(h.reshape(n,-1),8))
        with torch.no_grad():base=[(m.mlp(pool)[:,1]-m.mlp(pool)[:,0]).numpy() for m in models]
        rows.append(dict(key=q['key'],group=q['arm']['group_id'],family='chain',arm=q['arm']['arm'],n=n,
          end=max(i for i,(a,b) in enumerate(spans) if b>a),complete=q['label']['complete'],
          wrong=not(q['label']['complete'] and q['label']['final_state_correct']),
          onset=q['token_states']['global']['onset_token'],weight=.5,x=x,landmarks=lm,base=base))
    return rows

def train(fit,fold,mode,seed):
    groups=sorted({r['group'] for r in fit});by=collections.defaultdict(dict)
    for r in fit:by[r['group']][r['arm']]=r
    with torch.random.fork_rng():torch.manual_seed(seed);model=Branch(5376)
    initial=fr.state_hash(model);opt=torch.optim.Adam(model.parameters(),lr=.001)
    ys=[];weights=[]
    for r in fit:
        if fr.is_primary(r) and len(r['landmarks']):
            y=fr.supervision(r)[[s['index'] for s in r['landmarks']]];ys.append(y);weights.append(np.full(len(y),.5/len(y)))
    cw,_=t.class_weights(ys,weights,2)
    rng=np.random.default_rng(seed+100000);losses=[];pair_counts=collections.Counter()
    for epoch in range(20):
        order=rng.permutation(len(groups));total=0.;batches=0
        for batch in np.array_split(order,max(1,int(np.ceil(len(groups)/16)))):
            nat=[];nuisance=[];paired=[]
            for j in batch:
                arms=by[groups[j]];scores={a:model(torch.from_numpy(r['x'])) for a,r in arms.items()}
                for a in ('clean','irrelevant'):
                    r=arms[a]
                    if not len(r['landmarks']):continue
                    ix=[s['index'] for s in r['landmarks']];y=torch.from_numpy(fr.supervision(r)[ix]).float()
                    logits=torch.from_numpy(r['base'][fold][ix])+scores[a]
                    w=torch.from_numpy(cw)[y.long()]
                    nat.append((F.binary_cross_entropy_with_logits(logits,y,reduction='none')*w).mean())
                maps={a:{s['step']:(i,s) for i,s in enumerate(r['landmarks'])} for a,r in arms.items()}
                for a in ('irrelevant','decision_critical'):
                    for step in maps['clean'].keys()&maps[a].keys():
                        i,c=maps['clean'][step];k,d=maps[a][step]
                        diff=scores[a][k]-scores['clean'][i]
                        if a=='irrelevant' and c['wrong']==d['wrong'] and (not c['wrong'] or c['written']==d['written']):
                            nuisance.append(diff.square())
                        if a=='decision_critical' and c['wrong']!=d['wrong']:
                            paired.append(F.softplus(-diff*(1 if d['wrong'] else -1)))
            if not nat:continue
            loss=torch.stack(nat).mean()
            if mode in ('nuisance','paired') and nuisance:loss=loss+.1*torch.stack(nuisance).mean()
            if mode=='paired' and paired:loss=loss+.1*torch.stack(paired).mean()
            opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach());batches+=1
            if epoch==0:pair_counts.update(nuisance=len(nuisance),paired=len(paired))
        losses.append(total/batches)
    return model.eval(),dict(mode=mode,initial=initial,losses=losses,pair_counts=dict(pair_counts))

def risk(model,r,fold):
    delta=np.zeros(r['n'],np.float32)
    if model is not None:
        with torch.no_grad():values=model(torch.from_numpy(r['x'])).numpy()
        for s,v in zip(r['landmarks'],values):delta[s['index']:]=v
    return torch.sigmoid(torch.from_numpy(r['base'][fold]+delta)).numpy()

def main():
    torch.set_num_threads(2);seed=7;out=RUN/'paired_response_pilot'
    if out.exists():raise ValueError('Preserve existing pilot.')
    out.mkdir();names=('PAIRED_PROPAGATION_RESEARCH.md','paired_propagation_pilot.py','temporal_experiment.py','final_development_run.py')
    fr.save(out/'adoption.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),exploratory=True,hashes={n:bd.file_sha(bd.HERE/n) for n in names}))
    rows=load(seed);outcomes={m:[] for m in METHODS};logs=[]
    for fold,(eligible,cv,test,manifest) in enumerate(fr.partitions(rows,seed)):
        groups={r['group'] for r in eligible};fit=[r for r in rows if r['group'] in groups]
        starts=[]
        for mode in METHODS:
            model=None
            if mode!='baseline':
                model,log=train(fit,fold,mode,seed*100+fold);starts.append(log['initial']);logs.append(dict(fold=fold,**log))
                torch.save(model.state_dict(),out/f'{mode}_f{fold}.pt')
            rule=cal.choose_threshold(cv,[risk(model,r,fold) for r in cv],target=.08)
            outcomes[mode].extend(fr.output(r,risk(model,r,fold),rule,seed) for r in test)
        assert len(set(starts))==1
        fr.save(out/'outcomes.json',outcomes);fr.save(out/'training.json',logs)
        print('Paired response fold',fold+1,'/5 complete',flush=True)
    report=dict(exploratory=True,sealed_opened=False,methods={},comparisons={})
    for m,rr in outcomes.items():
        primary=[r for r in rr if fr.is_primary(r)];s=fr.summary(primary)
        s['pauc10']=float(roc_auc_score([r['wrong'] for r in primary],[r['score'] for r in primary],max_fpr=.1))
        report['methods'][m]=s
    aug=[r for r in outcomes['paired'] if fr.is_primary(r)]
    for m in ('baseline','generic','nuisance'):report['comparisons'][m]=dict(ci95=fr.paired_ci(aug,[r for r in outcomes[m] if fr.is_primary(r)]))
    a=report['methods']['paired'];report['pilot_gate']=a['pooled_problem_fpr']<=.1 and all(a['detection']>report['methods'][m]['detection'] and a['pauc10']>report['methods'][m]['pauc10'] for m in ('generic','nuisance'))
    fr.save(out/'report.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
