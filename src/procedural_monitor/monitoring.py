"""Exact three-position strict-threshold alert, with explicit completion distinction."""
import numpy as np

def trigger(risk,end,rule,persistence=3):
    risk=np.asarray(risk,float)
    if not 0<=end<len(risk) or persistence<1 or not np.isfinite(risk).all():raise ValueError('Invalid risks/end/persistence')
    if rule['no_alert']:return None
    for t in range(persistence-1,end+1):
        if min(risk[t-persistence+1:t+1])>rule['threshold']:return t
    return None

def hybrid_trigger(routing,checker):
    available=[x for x in [routing,checker] if x is not None];return min(available) if available else None
