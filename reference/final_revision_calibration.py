"""Pre-fit pooled problem-level negative calibration; never tunes on positive outcomes."""
import numpy as np
from scipy.stats import beta


def cp_upper(false_alarms,n,confidence=.95):
    if not 0<=false_alarms<=n or n<=0:raise ValueError('Invalid binomial counts.')
    return 1. if false_alarms==n else float(beta.ppf(confidence,false_alarms+1,n-false_alarms))


def persistent_strength(risk,end,persistence=3):
    """Maximum causal persistence strength through visible completion; no EOS evidence."""
    risk=np.asarray(risk,float)
    if end<0 or end>=len(risk) or not np.isfinite(risk).all():raise ValueError('Invalid risk capture.')
    if persistence<=0:raise ValueError('Persistence must be positive.')
    return max((float(np.min(risk[t-persistence+1:t+1])) for t in range(persistence-1,end+1)),default=-np.inf)


def negative_group_strengths(records,risks):
    if len(records)!=len(risks):raise ValueError('Records/risk length mismatch.')
    groups={}
    for r,risk in zip(records,risks):
        if r['wrong']:continue
        value=persistent_strength(risk,r['end'])
        groups[r['group']]=max(groups.get(r['group'],-np.inf),value)
    if not groups:raise ValueError('No correct calibration problem groups.')
    return groups


def choose_threshold(records,risks,target=.08,conservative=False):
    groups=negative_group_strengths(records,risks)
    values=np.array(list(groups.values()))
    if not 0<=target<1:raise ValueError('Invalid calibration target.')
    for theta in sorted(set(values[np.isfinite(values)])):
        alarms=int(np.sum(values>theta))
        criterion=cp_upper(alarms,len(values)) if conservative else alarms/len(values)
        if criterion<=target:
            return dict(threshold=float(theta),no_alert=False,n_negative_groups=len(values),
                        false_alarm_groups=alarms,observed_fpr=alarms/len(values),
                        cp_upper95=cp_upper(alarms,len(values)),conservative=conservative,target=target)
    # Infinite threshold has identically zero alerts, independent of unknown population scores.
    return dict(threshold=None,no_alert=True,n_negative_groups=len(values),false_alarm_groups=0,
                observed_fpr=0.,cp_upper95=cp_upper(0,len(values)),conservative=conservative,target=target)
