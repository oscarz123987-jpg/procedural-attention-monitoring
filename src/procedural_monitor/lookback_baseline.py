"""Original adapted Lookback feature extraction; not native published Lookback Lens."""
import numpy as np

def extract(attentions,prompt_length,query_start,query_end):
    features=[]
    for layer in attentions:
        ratios=[]
        for qi in range(query_start,query_end+1):
            row=layer[0,:,qi,:qi+1]
            if hasattr(row,'detach'):row=row.detach().float().cpu().numpy()
            context=row[:,:prompt_length].mean(1)
            generated=row[:,prompt_length:].mean(1) if qi>=prompt_length else np.zeros_like(context)
            ratios.append(context/np.maximum(context+generated,1e-12))
        features.append(np.mean(ratios,axis=0))
    return np.concatenate(features).astype(np.float32)
