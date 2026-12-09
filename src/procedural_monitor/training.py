"""Target-model retraining of the original MLP + residual-linear architecture.
Inputs are audited development-only captures, not model-generated synthetic evidence.
Original pretrained weights are shipped separately; this is an extensibility workflow.
"""
import hashlib,json,collections
from pathlib import Path
import numpy as np
from .hidden_state_probe import rolling

def load_records(manifest_path,view="routing"):
    p=Path(manifest_path);m=json.loads(p.read_text());records=[]
    if len(m.get('config_sha256',''))!=64:raise ValueError('Bind development manifest to its exact capture config hash')
    if not m['revision'] or m['revision'] in ['main','master']:raise ValueError('Resolved revision required')
    for record in m['records']:
        if record['role']!='development':raise ValueError('Training may read development captures only')
        path=p.parent/record['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Capture hash mismatch')
        with np.load(path,allow_pickle=False) as z:r={k:z[k] for k in z.files}
        if view!='routing':
            if view not in r:raise ValueError('Missing comparator capture view '+view)
            r['attention']=r[view]
        if str(r.get('config_sha256',''))!=m['config_sha256']:raise ValueError('Capture/config fingerprint mismatch')
        for k in ['states','attention','prior','indices','y']:
            if k not in r or not np.isfinite(r[k]).all():raise ValueError('Missing/nonfinite '+k)
        r.update(key=record['key'],group=record['group']);n=len(r['states'])
        if r['y'].shape!=(n,) or not set(np.unique(r['y']))<={0,1}:raise ValueError('Need binary causal token targets')
        if len(r['indices'])!=len(r['attention']) or r['prior'].shape!=(len(r['indices']),17) or np.any(r['indices']<0) or np.any(r['indices']>=n) or np.any(np.diff(r['indices'])<=0):raise ValueError('Landmark alignment mismatch')
        r['states']=r['states'].reshape(n,-1).astype(np.float32);r['pool']=rolling(r['states']);del r['states'];records.append(r)
    if not records:raise ValueError('Empty development manifest')
    if len({r['pool'].shape[1] for r in records})!=1 or len({r['attention'].shape[1] for r in records})!=1:raise ValueError('Incompatible target-model feature widths')
    if len({r['key'] for r in records})!=len(records):raise ValueError('Duplicate capture keys')
    return m,records

def _weights(y,w):
    counts=np.bincount(y,weights=w,minlength=2)
    if np.any(counts==0):raise ValueError('Training fold lacks a target class; no seed search')
    return (counts.sum()/(2*counts)).astype(np.float32)

def fit_pair(records,seed,probe_weights=None):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pad_sequence
    torch.manual_seed(seed);torch.set_num_threads(2)
    dim=records[0]['pool'].shape[1];probe=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,2));opt=torch.optim.Adam(probe.parameters(),lr=.001)
    sizes=collections.Counter(r['group'] for r in records)
    for r in records:r['w']=np.full(len(r['y']),1/(sizes[r['group']]*len(r['y'])),np.float32)
    cw=_weights(np.concatenate([r['y'] for r in records]),np.concatenate([r['w'] for r in records]));generator=torch.Generator().manual_seed(seed+100000)
    if probe_weights is not None:probe.load_state_dict({k.removeprefix('mlp.'):torch.from_numpy(v) for k,v in probe_weights.items()})
    for _ in range(3 if probe_weights is None else 0):
        for ix in torch.randperm(len(records),generator=generator).split(8):
            rr=[records[i] for i in ix.tolist()];x=pad_sequence([torch.from_numpy(r['pool']) for r in rr],batch_first=True);y=pad_sequence([torch.from_numpy(r['y'].astype(np.int64)) for r in rr],batch_first=True,padding_value=-1);w=pad_sequence([torch.from_numpy(r['w']) for r in rr],batch_first=True)
            pred=probe(x);loss=(F.cross_entropy(pred.transpose(1,2),y,weight=torch.from_numpy(cw),ignore_index=-1,reduction='none')*w).sum()/w.sum();opt.zero_grad();loss.backward();opt.step()
    probe.eval();xx=[];yy=[];ww=[];bb=[]
    for r in records:
        if not len(r['indices']):continue
        x=np.concatenate([r['attention'],r['prior']],1).astype(np.float32);xx.append(x);yy.append(r['y'][r['indices']]);ww.append(np.full(len(x),1/(sizes[r['group']]*len(x)),np.float32))
        with torch.no_grad():v=probe(torch.from_numpy(r['pool'])).numpy()
        bb.append((v[:,1]-v[:,0])[r['indices']])
    if not xx:raise ValueError('No training landmarks')
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww);base=np.concatenate(bb);mu=x.mean(0).astype(np.float32);sd=np.maximum(x.std(0),.01).astype(np.float32);x=(x-mu)/sd;cw=_weights(y,w)
    head=nn.Linear(x.shape[1],1);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias);opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01);rng=np.random.default_rng(seed)
    for _ in range(20):
        for ix in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/32)))):
            pred=head(torch.from_numpy(x[ix])).squeeze(-1)+torch.from_numpy(base[ix]);loss=(F.binary_cross_entropy_with_logits(pred,torch.from_numpy(y[ix]).float(),reduction='none')*torch.from_numpy(w[ix]*cw[y[ix]])).sum()/torch.from_numpy(w[ix]).sum();opt.zero_grad();loss.backward();opt.step()
    return {'mlp.'+k:v.detach().numpy() for k,v in probe.state_dict().items()},{'state.head.weight':head.weight.detach().numpy(),'state.head.bias':head.bias.detach().numpy(),'mean':mu,'scale':sd}

def train_bank(manifest_path,output,view="routing"):
    m,rows=load_records(manifest_path,view);out=Path(output)
    if out.exists():raise FileExistsError('Preserve existing training run')
    groups=sorted({r['group'] for r in rows})
    if len(groups)<10:raise ValueError('Need at least10 independent development groups for five folds')
    out.mkdir(parents=True);members=[];hashes={};folds=[]
    for seed in [7,42,137]:
        ordered=sorted(groups,key=lambda g:hashlib.sha256((str(seed)+'|'+g).encode()).hexdigest());assignment={g:i%5 for i,g in enumerate(ordered)}
        for fold in range(5):
            eligible=[g for g in groups if assignment[g]!=fold];np.random.default_rng(seed*100+fold).shuffle(eligible);validation=set(eligible[:int(.3*len(eligible))]);fit=set(eligible)-validation;held=set(groups)-set(eligible)
            # Inner validation and outer held-development remain unused by this fitter.
            pair=fit_pair([r for r in rows if r['group'] in fit],seed*100+fold);member={'seed':seed,'fold':fold}
            for kind,weights in zip(['probe','routing'],pair):
                name=f'{kind}_s{seed}_f{fold}.npz';np.savez_compressed(out/name,**weights);member[kind]=name;hashes[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
            members.append(member);folds.append(dict(seed=seed,fold=fold,fit_groups=sorted(fit),inner_validation_groups=sorted(validation),held_development_groups=sorted(held)))
    meta=dict(feature_view=view,model_name=m['model_name'],revision=m['revision'],config_sha256=m['config_sha256'],feature_dimension=rows[0]['attention'].shape[1]+17,members=members,sha256=hashes,all_development_groups=groups,folds=folds,scientific_status='Retrained target-model bank; no qualified performance or calibrated threshold yet',recipe='Original MLP3epochs/residual20epochs; generalized group weighting and SHA-based grouped folds. Not claimed bit-exact retraining of historical bank.',input_manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest())
    (out/'bundle.json').write_text(json.dumps(meta,indent=2)+'\n');return meta
