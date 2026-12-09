"""Instruction-conditioned hidden-state prediction error, without answer verification."""
import json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
import paired_propagation_pilot as pp
import final_development_run as fr
import final_revision_calibration as cal
import bench_data as bd
from temporal_experiment_data import RUN
D=2688

def enrich(rows):
    records={r['key']:r for r in bd.load_outputs(RUN,'dev',purpose='instruction_innovation_pilot')}
    for r in rows:
        p=records[r['key']]['problem'];v=r['x'][:,:D];prev=[];op=[];prior=[]
        for j,s in enumerate(r['landmarks']):
            k=s['step'];o=p['steps'][k-1];z=[float(o['kind']==a) for a in ('add','sub','mul')]+[o['arg']/15]
            prev.append(v[j-1] if j and r['landmarks'][j-1]['step']==k-1 else r['x'][j,:D]-r['x'][j,D:])
            op.append(z)
            before=p['steps'][k-2] if k>1 else {};after=p['steps'][k] if k<len(p['steps']) else {}
            features=z+[k/5,float(before.get('kind')==o['kind']),float(before.get('arg')==o['arg']),float(after.get('kind')==o['kind']),float(after.get('arg')==o['arg'])]
            prior.append(features+[0.]*(17-len(features)))
        r['prev']=np.array(prev,np.float32).reshape(-1,D);r['op']=np.array(op,np.float32).reshape(-1,4);r['prior']=np.array(prior,np.float32).reshape(-1,17)
        r['position']=np.array([s['step']/5 for s in r['landmarks']],np.float32).reshape(-1,1)

def design(z,op,pos,mode):
    if mode=='generic':op=np.zeros_like(op)
    return np.concatenate([z,pos,op,(z[:,:,None]*op[:,None,:]).reshape(len(z),-1)],1)

class Innovation(nn.Module):
    def __init__(self,pa,pd,ridge,mu,sd,head,mode):
        super().__init__();self.pa=pa;self.pd=pd;self.ridge=ridge;self.mu=mu;self.sd=sd;self.head=head;self.mode=mode
    def raw(self,r):
        if self.mode=='prompt':return r['prior']
        z=self.pa.transform(r['prev']);actual=self.pd.transform(r['x'][:,:D]-r['prev'])
        residual=(actual-self.ridge.predict(design(z,r['op'],r['position'],self.mode)))/np.maximum(np.sqrt(self.pd.explained_variance_),.01)
        return np.concatenate([residual,np.mean(residual**2,axis=1)[:,None]],1).astype(np.float32)
    def values(self,r):
        with torch.no_grad():return self.head(torch.from_numpy((self.raw(r)-self.mu)/self.sd)).numpy().ravel()

def train(fit,fold,mode,seed):
    natural=[r for r in fit if fr.is_primary(r) and len(r['x'])];pa=pd=ridge=None
    if mode!='prompt':
        xp=[];delta=[];ops=[];pos=[]
        for r in natural:
            ix=[j for j,s in enumerate(r['landmarks']) if not s['wrong']]
            if ix:xp.append(r['prev'][ix]);delta.append(r['x'][ix,:D]-r['prev'][ix]);ops.append(r['op'][ix]);pos.append(r['position'][ix])
        xp=np.concatenate(xp);delta=np.concatenate(delta);ops=np.concatenate(ops);pos=np.concatenate(pos)
        pa=PCA(n_components=16,svd_solver='randomized',random_state=seed).fit(xp)
        pd=PCA(n_components=16,svd_solver='randomized',random_state=seed).fit(delta)
        if mode=='shuffled':ops=ops[np.random.default_rng(seed).permutation(len(ops))]
        ridge=Ridge(alpha=10).fit(design(pa.transform(xp),ops,pos,mode),pd.transform(delta))
    head=nn.Linear(17,1);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    model=Innovation(pa,pd,ridge,None,None,head,mode)
    x=np.concatenate([model.raw(r) for r in natural]);model.mu=x.mean(0).astype(np.float32);model.sd=np.maximum(x.std(0),.01).astype(np.float32);x=(x-model.mu)/model.sd
    y=np.concatenate([fr.supervision(r)[[s['index'] for s in r['landmarks']]] for r in natural]);w=np.concatenate([np.full(len(r['x']),.5/len(r['x'])) for r in natural]).astype(np.float32)
    base=np.concatenate([r['base'][fold][[s['index'] for s in r['landmarks']]] for r in natural]);cw=fr.balanced_class_weights(y,w).astype(np.float32)
    opt=torch.optim.Adam(head.parameters(),lr=.001);rng=np.random.default_rng(seed)
    for epoch in range(20):
        for ix in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/32)))):
            logits=head(torch.from_numpy(x[ix])).squeeze(-1)+torch.from_numpy(base[ix]);ww=torch.from_numpy(w[ix]*cw[y[ix]])
            loss=(F.binary_cross_entropy_with_logits(logits,torch.from_numpy(y[ix]).float(),reduction='none')*ww).sum()/torch.from_numpy(w[ix]).sum()
            opt.zero_grad();loss.backward();opt.step()
    return model

def risk(model,r,fold):
    delta=np.zeros(r['n'],np.float32)
    if model is not None and len(r['x']):
        for s,v in zip(r['landmarks'],model.values(r)):delta[s['index']:]=v
    return torch.sigmoid(torch.from_numpy(r['base'][fold]+delta)).numpy()

def main():
    import pickle
    torch.set_num_threads(2);out=RUN/'instruction_innovation_pilot'
    if out.exists():raise ValueError('Preserve existing experiment.')
    out.mkdir();fr.save(out/'adoption.json',dict(exploratory=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),hashes={n:bd.file_sha(bd.HERE/n) for n in ('INSTRUCTION_INNOVATION_DECLARATION.md','instruction_innovation_pilot.py','paired_propagation_pilot.py')}))
    rows=pp.load(7);enrich(rows);results={m:[] for m in ('baseline','generic','shuffled','prompt','instruction')}
    for fold,(eligible,cv,test,manifest) in enumerate(fr.partitions(rows,7)):
        groups={r['group'] for r in eligible};fit=[r for r in rows if r['group'] in groups]
        for mode in results:
            model=None if mode=='baseline' else train(fit,fold,mode,700+fold)
            if model is not None:
                with open(out/f'{mode}_f{fold}.pkl','wb') as f:pickle.dump(model,f)
            rule=cal.choose_threshold(cv,[risk(model,r,fold) for r in cv],target=.08)
            results[mode].extend(fr.output(r,risk(model,r,fold),rule,7) for r in test)
        fr.save(out/'outcomes.json',results);print('Instruction innovation fold',fold+1,'/5 complete',flush=True)
    report=dict(exploratory=True,sealed_opened=False,methods={},comparisons={});primary={m:[r for r in rr if fr.is_primary(r)] for m,rr in results.items()}
    for m,rr in primary.items():
        report['methods'][m]=fr.summary(rr);report['methods'][m]['pauc10']=float(roc_auc_score([r['wrong'] for r in rr],[r['score'] for r in rr],max_fpr=.1))
    for m in ('baseline','generic','shuffled','prompt'):report['comparisons'][m]=fr.paired_ci(primary['instruction'],primary[m])
    a=report['methods']['instruction'];report['pilot_gate']=a['pooled_problem_fpr']<=.1 and all(a['detection']>report['methods'][m]['detection'] and report['comparisons'][m][0]>0 for m in ('generic','shuffled','prompt'))
    fr.save(out/'report.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
