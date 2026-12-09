import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
import paired_propagation_pilot as pp
import instruction_innovation_pilot as ip
import final_development_run as fr
import final_revision_calibration as cal
import bench_data as bd
from temporal_experiment_data import RUN

def matrix(r,mode):
    state=np.zeros((len(r['x']),336),np.float32) if mode=='prompt' else r['attention_'+mode]
    return np.concatenate([state,r['prior']],1)

class Head(nn.Module):
    def __init__(self,mu,sd,mode):
        super().__init__();self.head=nn.Linear(353,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias);self.mu=mu;self.sd=sd;self.mode=mode
    def values(self,r):
        with torch.no_grad():return self.head(torch.from_numpy((matrix(r,self.mode)-self.mu)/self.sd)).numpy().ravel()

def train(fit,fold,mode,seed):
    natural=[r for r in fit if fr.is_primary(r) and len(r['x'])]
    x=np.concatenate([matrix(r,mode) for r in natural]);mu=x.mean(0).astype(np.float32);sd=np.maximum(x.std(0),.01).astype(np.float32);x=(x-mu)/sd
    model=Head(mu,sd,mode);y=np.concatenate([fr.supervision(r)[[s['index'] for s in r['landmarks']]] for r in natural]);w=np.concatenate([np.full(len(r['x']),.5/len(r['x'])) for r in natural]).astype(np.float32)
    base=np.concatenate([r['base'][fold][[s['index'] for s in r['landmarks']]] for r in natural]);cw=fr.balanced_class_weights(y,w).astype(np.float32)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01);rng=np.random.default_rng(seed);losses=[]
    for epoch in range(20):
        total=0.;batches=0
        for ix in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/32)))):
            logits=model.head(torch.from_numpy(x[ix])).squeeze(-1)+torch.from_numpy(base[ix]);ww=torch.from_numpy(w[ix]*cw[y[ix]])
            loss=(F.binary_cross_entropy_with_logits(logits,torch.from_numpy(y[ix]).float(),reduction='none')*ww).sum()/torch.from_numpy(w[ix]).sum()
            opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach());batches+=1
        losses.append(total/batches)
    model.training_log=dict(losses=losses,rows=len(y),positives=int(y.sum()),head_weight_norm=float(model.head.weight.detach().norm()))
    return model.eval()

def main():
    import pickle
    p=argparse.ArgumentParser();p.add_argument('--capture',default='attention_provenance');args=p.parse_args()
    torch.set_num_threads(2);capture=RUN/args.capture;out=RUN/(args.capture+'_fit')
    if out.exists():raise ValueError('Preserve existing fit.')
    rows=pp.load(7);ip.enrich(rows)
    for r in rows:
        if not fr.is_primary(r):continue
        path=capture/(r['key']+'.npz')
        if not path.exists():raise ValueError('Incomplete capture: '+str(path))
        with np.load(path) as z:
            assert z['indices'].tolist()==[s['index'] for s in r['landmarks']]
            for mode in ('generic','routing'):
                r['attention_'+mode]=z[mode].astype(np.float32);assert r['attention_'+mode].shape==(len(r['x']),336)
    out.mkdir();fr.save(out/'adoption.json',dict(exploratory=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),hashes={n:bd.file_sha(bd.HERE/n) for n in ('ATTENTION_PROVENANCE_FIT.md','attention_provenance_fit.py','instruction_innovation_pilot.py')},capture=args.capture))
    results={m:[] for m in ('baseline','prompt','generic','routing')};rules=[];logs=[]
    for fold,(fit,cv,test,manifest) in enumerate(fr.partitions(rows,7)):
        test=[r for r in test if fr.is_primary(r)]
        for mode in results:
            model=None if mode=='baseline' else train(fit,fold,mode,700+fold)
            if model is not None:
                torch.save(dict(state=model.state_dict(),mean=torch.from_numpy(model.mu),scale=torch.from_numpy(model.sd),mode=mode),out/f'{mode}_f{fold}.pt');logs.append(dict(fold=fold,mode=mode,**model.training_log))
            rule=cal.choose_threshold(cv,[ip.risk(model,r,fold) for r in cv],target=.08);rules.append(dict(fold=fold,mode=mode,**rule))
            results[mode].extend(fr.output(r,ip.risk(model,r,fold),rule,7) for r in test)
        fr.save(out/'outcomes.json',results);fr.save(out/'rules.json',rules);fr.save(out/'training.json',logs);print('Attention fit fold',fold+1,'/5 complete',flush=True)
    report=dict(exploratory=True,sealed_opened=False,methods={},comparisons={})
    for m,rr in results.items():
        report['methods'][m]=fr.summary(rr);report['methods'][m]['pauc10']=float(roc_auc_score([r['wrong'] for r in rr],[r['score'] for r in rr],max_fpr=.1))
    for m in ('baseline','generic','prompt'):report['comparisons'][m]=fr.paired_ci(results['routing'],results[m])
    a=report['methods']['routing'];report['pilot_gate']=a['pooled_problem_fpr']<=.1 and all(a['detection']>report['methods'][m]['detection'] and report['comparisons'][m][0]>0 for m in ('generic','prompt'))
    fr.save(out/'report.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
