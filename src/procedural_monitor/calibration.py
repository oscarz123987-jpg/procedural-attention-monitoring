"""Frozen negative-group calibration; never chooses a threshold on positive errors."""
import numpy as np
from .monitoring import trigger

def persistent_strength(risk,end,persistence=3):
    risk=np.asarray(risk,float)
    if end<0 or end>=len(risk) or not np.isfinite(risk).all() or persistence<1:raise ValueError('Invalid risk capture')
    return max((float(min(risk[t-persistence+1:t+1])) for t in range(persistence-1,end+1)),default=-np.inf)

def choose_threshold(records,risks,target=.05):
    if len(records)!=len(risks) or not 0<=target<1:raise ValueError('Invalid calibration inputs')
    groups={}
    for r,risk in zip(records,risks):
        if r['split']!='calibration':raise ValueError('Threshold selection requires separately designated calibration groups')
        if not r['wrong']:groups[r['group']]=max(groups.get(r['group'],-np.inf),persistent_strength(risk,r['end']))
    if not groups:raise ValueError('No correct calibration groups')
    values=np.asarray(list(groups.values()))
    for theta in sorted(set(values[np.isfinite(values)])):
        fa=int(sum(values>theta))
        if fa/len(values)<=target:return dict(threshold=float(theta),no_alert=False,target=target,n_negative_groups=len(groups),false_alarm_groups=fa,observed_fpr=fa/len(values))
    return dict(threshold=None,no_alert=True,target=target,n_negative_groups=len(groups),false_alarm_groups=0,observed_fpr=0.)

def assert_disjoint(**splits):
    seen={}
    for name,groups in splits.items():
        for group in set(groups):
            if group in seen:raise ValueError('Problem-group leakage between '+seen[group]+' and '+name)
            seen[group]=name
