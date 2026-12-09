"""Endpoint recounts preserve paired problem groups and trajectory weights."""
import collections
import numpy as np

def summary(rows):
    if not rows:raise ValueError('Empty evaluation')
    groups=collections.defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    neg=[v for v in groups.values() if any(not r['wrong'] for r in v)];positive=[r for r in rows if r['wrong']]
    fa=sum(any(not r['wrong'] and r['trigger'] is not None for r in v) for v in neg)
    weight=sum(r['weight'] for r in positive)
    return dict(incorrect_trajectories=len(positive),caught=sum(bool(r['early']) for r in positive),detection=sum(r['weight']*r['early'] for r in positive)/weight if weight else None,negative_groups=len(neg),false_alarm_groups=fa,observed_group_fpr=fa/len(neg) if neg else None)

def paired_group_interval(a,b,resamples=10000,seed=7):
    aa={r['key']:r for r in a};bb={r['key']:r for r in b}
    if set(aa)!=set(bb):raise ValueError('Paired key mismatch')
    groups=collections.defaultdict(lambda:np.zeros(3))
    for k,r in aa.items():
        s=bb[k]
        if any(r[x]!=s[x] for x in ['group','wrong','weight']):raise ValueError('Paired metadata mismatch')
        if r['wrong']:groups[r['group']]+=np.array([r['weight']*r['early'],s['weight']*s['early'],r['weight']])
        else:groups[r['group']]+=0
    x=np.asarray(list(groups.values()));rng=np.random.default_rng(seed);samples=[]
    for _ in range(resamples):
        v=x[rng.integers(0,len(x),len(x))].sum(0)
        if v[2]>0:samples.append((v[0]-v[1])/v[2])
    if not samples:raise ValueError('No positive bootstrap mass')
    return np.quantile(samples,[.025,.975]).tolist()

def weighted_auroc(rows):
    buckets=collections.defaultdict(lambda:[0.,0.])
    for r in rows:buckets[r['score']][int(r['wrong'])]+=r['weight']
    neg=sum(v[0] for v in buckets.values());pos=sum(v[1] for v in buckets.values());lower=total=0.
    if not neg or not pos:return None
    for _,(n,p) in sorted(buckets.items()):total+=p*(lower+.5*n);lower+=n
    return total/(pos*neg)

def original_paired_interval(a,b,resamples=2000):
    """Historical fr.paired_ci: resample sorted groups containing wrong trajectories."""
    def collect(rows):
        groups=collections.defaultdict(lambda:[0.,0.])
        for r in rows:
            if r['wrong']:groups[r['group']][0]+=r['weight']*r['early'];groups[r['group']][1]+=r['weight']
        return groups
    aa=collect(a);bb=collect(b)
    if set(aa)!=set(bb):raise ValueError('Paired denominator mismatch')
    ids=sorted(aa)
    if not ids:raise ValueError('No wrong trajectory groups')
    an=np.array([aa[g][0] for g in ids]);bn=np.array([bb[g][0] for g in ids]);den=np.array([aa[g][1] for g in ids]);rng=np.random.default_rng(0);draw=[]
    for _ in range(resamples):
        ix=rng.integers(0,len(ids),len(ids));draw.append(float((an[ix].sum()-bn[ix].sum())/den[ix].sum()))
    return np.quantile(draw,[.025,.975]).tolist()
