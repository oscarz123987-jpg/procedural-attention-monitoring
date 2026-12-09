"""Experiment B training: fresh development only, matched causal encoders."""
import argparse,collections,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import bench_data as bd
import final_development_run as fr
import final_revision_calibration as cal
from rthd_propagation import rolling
from temporal_experiment_data import RUN

METHODS=('aligned','temporal','temporal_aux')
CLASSES=('correct','new_error','propagated_error','recovered')

def auxiliary_targets(label,spans,text=None):
    y=np.full(len(spans),-1,np.int64)
    for s in label['steps']:
        if s['cls'] not in CLASSES or not s.get('span'):continue
        end=s['span'][1]
        if text is not None:
            delimiter=text.find('\n',end)
            end=delimiter+1 if delimiter>=0 else len(text)
        # Position t observes tokens strictly BEFORE t, never its own result.
        t=next((i for i in range(1,len(spans)) if spans[i-1][1]>=end),None)
        if t is not None:y[t]=CLASSES.index(s['cls'])
    return y

def load_rows(run):
    design,items=bd.load_items(run)
    records=bd.load_outputs(run,'dev',purpose='fresh_temporal_B')
    if len(records)!=720:raise ValueError('Fresh development incomplete; no partial-data fitting.')
    rows=[]
    for r in records:
        _,p=bd.out_paths(run,dict(role='dev',problem=r['problem'],arm=r['arm']))
        spans=r['token_spans']
        if spans is None:raise ValueError('Missing spans; no silent exclusions.')
        with np.load(p) as z:h=z['states'].astype(np.float32).reshape(len(spans),-1)
        if not np.isfinite(h).all():raise ValueError('Nonfinite states.')
        end=max(i for i,(a,b) in enumerate(spans) if b>a)
        wrong=not(r['label']['complete'] and r['label']['final_state_correct'])
        onset=r['token_states']['global']['onset_token']
        rows.append(dict(key=r['key'],group=r['arm']['group_id'],family='chain',arm=r['arm']['arm'],
                         n=len(h),end=end,wrong=wrong,onset=onset,complete=r['label']['complete'],weight=.5,
                         states=h,pool=rolling(h,8),aux=auxiliary_targets(r['label'],spans,r['text'])))
    return rows

class Detector(nn.Module):
    def __init__(self,dim,temporal):
        super().__init__();self.temporal=temporal
        if temporal:
            self.project=nn.Linear(2*dim,32);self.gru=nn.GRU(32,32,batch_first=True)
            self.main=nn.Linear(32,2);self.aux=nn.Linear(32,4)
        else:self.mlp=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,x):
        if not self.temporal:return self.mlp(x),None
        delta=torch.cat([torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]],dim=1)
        z,_=self.gru(torch.relu(self.project(torch.cat([x,delta],dim=-1))))
        return self.main(z),self.aux(z)

def init_model(dim,method,seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed);return Detector(dim,method!='aligned')

def class_weights(ys,weights,k):
    counts=np.zeros(k)
    for y,w in zip(ys,weights):
        good=y>=0
        counts+=np.bincount(y[good],weights=w[good],minlength=k)
    cw=np.zeros(k,np.float32);present=counts>0
    cw[present]=counts.sum()/(present.sum()*counts[present])
    return cw,counts

def support(fit):
    counts={c:dict(targets=0,groups=set()) for c in CLASSES}
    for r in fit:
        for k,c in enumerate(CLASSES):
            n=int(np.sum(r['aux']==k));counts[c]['targets']+=n
            if n:counts[c]['groups'].add(r['group'])
    return {c:dict(targets=x['targets'],groups=len(x['groups'])) for c,x in counts.items()}

def train(fit,evaluation,method,seed):
    model=init_model(fit[0]['states'].shape[1],method,seed)
    initial=fr.state_hash(model)
    ys=[fr.supervision(r) for r in fit]
    mw=[np.full(r['n'],1/(3*r['n']),np.float32) for r in fit]
    aw=[np.full(r['n'],1/(3*max(1,int(np.sum(r['aux']>=0)))),np.float32) for r in fit]
    cw,mc=class_weights(ys,mw,2);acw,ac=class_weights([r['aux'] for r in fit],aw,4)
    if np.any(mc==0):raise ValueError('Missing main training class.')
    orders=fr.batch_orders(len(fit),seed+100000)
    order_hash=hashlib.sha256(b''.join(o.numpy().tobytes() for o in orders)).hexdigest()
    opt=torch.optim.Adam(model.parameters(),lr=.001);logs=[]
    for order in orders:
        loss_sum=0.;batches=0
        for ix in order.split(8):
            ids=ix.tolist()
            x=pad_sequence([torch.from_numpy(fit[i]['pool' if method=='aligned' else 'states']) for i in ids],batch_first=True)
            y=pad_sequence([torch.from_numpy(ys[i]) for i in ids],batch_first=True,padding_value=-1)
            a=pad_sequence([torch.from_numpy(fit[i]['aux']) for i in ids],batch_first=True,padding_value=-1)
            w=pad_sequence([torch.from_numpy(mw[i]) for i in ids],batch_first=True)
            wa=pad_sequence([torch.from_numpy(aw[i]) for i in ids],batch_first=True)
            main,aux=model(x)
            loss=(F.cross_entropy(main.transpose(1,2),y,weight=torch.from_numpy(cw),ignore_index=-1,reduction='none')*w).sum()/w.sum()
            if method=='temporal_aux' and (a>=0).any():
                good=a>=0
                extra=(F.cross_entropy(aux.transpose(1,2),a,weight=torch.from_numpy(acw),ignore_index=-1,reduction='none')*wa).sum()/wa[good].sum()
                loss=loss+.2*extra
            opt.zero_grad();loss.backward();opt.step();loss_sum+=float(loss.detach());batches+=1
        logs.append(loss_sum/batches)
    model.eval()
    with torch.no_grad():
        scores=[torch.softmax(model(torch.from_numpy(r['pool' if method=='aligned' else 'states']).unsqueeze(0))[0],dim=-1)[0,:,1].numpy() for r in evaluation]
    return scores,dict(method=method,initial_weights_sha256=initial,batch_orders_sha256=order_hash,
                      losses=logs,main_class_counts=mc.tolist(),aux_class_counts=ac.tolist(),
                      parameter_count=sum(p.numel() for p in model.parameters()))

def fit_run(run):
    run=Path(run);out=run/'analysis'
    if out.exists():raise ValueError('Preserve previous fit; no overwrite or refit.')
    adoption=json.loads((run/'adoption.json').read_text())
    for n,h in adoption['hashes'].items():
        if bd.file_sha(bd.HERE/n)!=h:raise ValueError('Adopted source changed: '+n)
    out.mkdir();rows=load_rows(run)
    results={m:[] for m in METHODS};all_logs=[];rule_logs=[]
    # Record ALL counts and partitions before ANY real-data fitting.
    parts={};manifests=[]
    for seed in fr.SEEDS:
        parts[seed]=fr.partitions(rows,seed)
        for fold,(eligible,cv,test,manifest) in enumerate(parts[seed]):
            groups={r['group'] for r in eligible}
            fit=[r for r in rows if r['group'] in groups]
            counts=support(fit)
            manifests.append(dict(seed=seed,fold=fold,partition=manifest,auxiliary_support=counts))
    fr.save(out/'pre_fit_manifest.json',manifests)
    if any(x['auxiliary_support'][c]['groups']<20 for x in manifests for c in CLASSES[:3]):
        fr.save(out/'status.json',dict(status='blocked_auxiliary_support',no_fitting=True));return
    fr.save(out/'status.json',dict(status='fitting',sealed_roles_opened=False))
    for seed in fr.SEEDS:
        for fold,(eligible,cv,test,manifest) in enumerate(parts[seed]):
            groups={r['group'] for r in eligible};fit=[r for r in rows if r['group'] in groups]
            logs=[]
            for method in METHODS:
                scores,log=train(fit,cv+test,method,seed*100+fold)
                logs.append(log);all_logs.append(dict(seed=seed,fold=fold,**log))
                rule=cal.choose_threshold(cv,scores[:len(cv)],target=.08)
                rule_logs.append(dict(seed=seed,fold=fold,method=method,rule=rule))
                for r,s in zip(test,scores[len(cv):]):results[method].append(fr.output(r,s,rule,seed))
                np.savez_compressed(out/f'risks_s{seed}_f{fold}_{method}.npz',**{str(i):s for i,s in enumerate(scores)})
            assert logs[1]['initial_weights_sha256']==logs[2]['initial_weights_sha256']
            assert logs[1]['batch_orders_sha256']==logs[2]['batch_orders_sha256']
            fr.save(out/'training.json',all_logs);fr.save(out/'rules.json',rule_logs);fr.save(out/'outcomes.json',results)
            fr.save(out/f'keys_s{seed}_f{fold}.json',[r['key'] for r in cv+test])
            print(f'Temporal B seed {seed} fold {fold+1}/5 complete',flush=True)
    report=dict(methods={},comparisons={},confirmatory=False)
    for method,rr in results.items():
        report['methods'][method]=dict(primary=[fr.summary([r for r in rr if r['seed']==seed and fr.is_primary(r)]) for seed in fr.SEEDS],
            arms={arm:[fr.summary([r for r in rr if r['seed']==seed and r['arm']==arm]) for seed in fr.SEEDS] for arm in ('clean','irrelevant','decision_critical')})
    aug=[r for r in results['temporal_aux'] if fr.is_primary(r)]
    for base in ('aligned','temporal'):
        rr=[r for r in results[base] if fr.is_primary(r)]
        diffs=[fr.summary([r for r in aug if r['seed']==s])['detection']-fr.summary([r for r in rr if r['seed']==s])['detection'] for s in fr.SEEDS]
        report['comparisons'][base]=dict(seed_differences=diffs,ci95=fr.paired_ci(aug,rr))
    c=report['comparisons']['temporal'];fpr=[x['pooled_problem_fpr'] for x in report['methods']['temporal_aux']['primary']]
    report['development_support']=all(d>0 for d in c['seed_differences']) and c['ci95'][0]>0 and all(v<=.1 for v in fpr)
    report['next_action']='freeze_for_separate_confirmation' if report['development_support'] else 'stop_and_write_up'
    fr.save(out/'report.json',report);fr.save(out/'status.json',dict(status='complete',sealed_roles_opened=False,development_support=report['development_support']))
    print(json.dumps(report['comparisons']),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=RUN);a=ap.parse_args()
    torch.set_num_threads(2);fit_run(a.run)
