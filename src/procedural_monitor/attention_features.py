"""Original per-head routing and generic channels, flattened layer/head/channel."""
import numpy as np

def channels(attention,masks,prompt_length,query):
    a=np.asarray(attention,np.float32)
    if a.ndim!=2 or a.shape[1]!=query+1 or not np.isfinite(a).all() or np.any(a<0) or np.max(abs(a.sum(1)-1))>=.015:raise ValueError('Need normalized causal head/query attention')
    current,neighbor,previous,allop=[np.asarray(m,bool)[:query+1] for m in masks]
    total=a[:,allop].sum(1);cur=a[:,current].sum(1)/(total+1e-8);near=a[:,neighbor].sum(1)/(total+1e-8);carry=a[:,previous].sum(1)
    routing=np.stack([cur,near,carry,carry*(1-cur)],1)
    context=a[:,:prompt_length].sum(1);generated=a[:,prompt_length:].sum(1);entropy=-(a*np.log(a+1e-8)).sum(1)/np.log(max(query+1,2));peak=a.max(1)
    return routing,np.stack([context,generated,entropy,peak],1)

def extract(attentions,masks,prompt_length,query_start,query_end,layers=(5,11,17),heads=None):
    if not 0<=query_start<=query_end:raise ValueError('Invalid causal query order')
    rr=[];gg=[]
    for layer in layers:
        pair=[]
        for query in [query_start,query_end]:
            x=attentions[layer]
            a=x[0,:,query,:query+1]
            if hasattr(a,'detach'):a=a.detach().float().cpu().numpy()
            if heads is not None:a=a[list(heads)]
            pair.append(channels(a,masks,prompt_length,query))
        rr.append(np.concatenate([pair[1][0],pair[1][0]-pair[0][0]],1).ravel());gg.append(np.concatenate([pair[1][1],pair[1][1]-pair[0][1]],1).ravel())
    return np.concatenate(rr).astype(np.float32),np.concatenate(gg).astype(np.float32)

def prompt_covariates(operations,step_numbers):
    features=[]
    for k in step_numbers:
        o=operations[k-1];b=operations[k-2] if k>1 else {};a=operations[k] if k<len(operations) else {}
        if o['kind'] not in ['add','sub','mul']:raise ValueError('Original covariates require arithmetic chain operations')
        f=[float(o['kind']==v) for v in ['add','sub','mul']]+[o['arg']/15,k/5,float(b.get('kind')==o['kind']),float(b.get('arg')==o['arg']),float(a.get('kind')==o['kind']),float(a.get('arg')==o['arg'])]
        features.append(f+[0.]*(17-len(f)))
    return np.asarray(features,np.float32).reshape(-1,17)
