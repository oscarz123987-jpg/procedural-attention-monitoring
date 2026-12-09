"""Original aligned MLP, with eight-state causal mean pooling. NumPy inference."""
import numpy as np

def rolling(states,width=8):
    x=np.asarray(states,np.float32)
    if x.ndim!=2 or width<1 or not np.isfinite(x).all():raise ValueError('Invalid hidden states or width')
    cs=np.cumsum(x,axis=0,dtype=np.float64);out=np.empty_like(x)
    for t in range(len(x)):
        a=max(0,t-width+1);out[t]=(cs[t]-(cs[a-1] if a else 0))/(t-a+1)
    return out

class HiddenStateProbe:
    def __init__(self,weights):
        self.w=weights
        for k in ['mlp.0.weight','mlp.0.bias','mlp.2.weight','mlp.2.bias']:
            if k not in weights:raise ValueError('Missing genuine probe tensor: '+k)
    def logits(self,states):
        x=rolling(states)
        if x.shape[1]!=self.w['mlp.0.weight'].shape[1]:raise ValueError('Hidden width incompatible with trained probe; retrain on target model')
        h=np.maximum(x@self.w['mlp.0.weight'].T+self.w['mlp.0.bias'],0)
        y=h@self.w['mlp.2.weight'].T+self.w['mlp.2.bias'];return y[:,1]-y[:,0]
