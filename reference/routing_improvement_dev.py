"""Routing improvement over Lookback: development check. See ROUTING_IMPROVEMENT_DEV_DECLARATION.md.

Temporal-B development only. Reference routing / Lookback numbers come from the already-saved heads (as in
combo_routing_lookback_dev.py); candidates J1-J3 are trained once each on the same folds and seeds.

    python routing_improvement_dev.py
"""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bench_data as bd
import final_development_run as fr
import final_revision_calibration as cal
import followup_studies as fs          # registers the 'lookback' feature mode on ar.matrix
import attention_provenance_robustness as ar
import instruction_innovation_pilot as ip
import paired_propagation_pilot as pp
from temporal_experiment_data import RUN as B_RUN

OUT = B_RUN / 'routing_improvement_dev'
DECL = 'ROUTING_IMPROVEMENT_DEV_DECLARATION.md'
SEEDS = (7, 42, 137)
ROUTE_DIR = {7: B_RUN / 'attention_provenance_fp32_fit', 42: B_RUN / 'attention_provenance_fp32_robustness_s42',
             137: B_RUN / 'attention_provenance_fp32_robustness_s137'}
LOOK_DIR = fs.OUT / 'lookback_heads'
GATE = dict(min_mean_gain_over_lookback=0.03, positive_every_seed=True, max_fpr=0.10)
CANDIDATES = ('J1', 'J2', 'J3')
METHODS = ('routing', 'lookback') + CANDIDATES


def saved_head(path, mode):
    s = torch.load(path, weights_only=True)
    h = ar.Head(s['mean'].numpy(), s['scale'].numpy(), mode)
    h.load_state_dict(s['state'])
    return h.eval()


def features(r, mode):
    now = np.concatenate([r['attention_routing'], r['attention_lookback'], r['prior']], 1)
    if mode != 'J3':
        return now
    att = np.concatenate([r['attention_routing'], r['attention_lookback']], 1)
    prev = np.zeros_like(att)
    prev[1:] = att[:-1]
    return np.concatenate([now, prev], 1)


class Cand(nn.Module):
    def __init__(self, d, mode, mu, sd, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            if mode == 'J2':
                self.net = nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 1))
            else:
                self.net = nn.Sequential(nn.Linear(d, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.mode, self.mu, self.sd = mode, mu, sd

    def values(self, r):
        with torch.no_grad():
            return self.net(torch.from_numpy((features(r, self.mode) - self.mu) / self.sd)).numpy().ravel()


def train(fit, fold, mode, seed):
    """Same recipe as attention_provenance_robustness.train, with the candidate's input and head."""
    natural = [r for r in fit if fr.is_primary(r) and len(r['x'])]
    x = np.concatenate([features(r, mode) for r in natural])
    mu = x.mean(0).astype(np.float32)
    sd = np.maximum(x.std(0), .01).astype(np.float32)
    x = ((x - mu) / sd).astype(np.float32)
    model = Cand(x.shape[1], mode, mu, sd, seed)
    y = np.concatenate([fr.supervision(r)[[s['index'] for s in r['landmarks']]] for r in natural])
    w = np.concatenate([np.full(len(r['x']), .5 / len(r['x'])) for r in natural]).astype(np.float32)
    base = np.concatenate([r['base'][fold][[s['index'] for s in r['landmarks']]] for r in natural])
    cw = fr.balanced_class_weights(y, w).astype(np.float32)
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    rng = np.random.default_rng(seed)
    losses = []
    for epoch in range(20):
        total, batches = 0., 0
        for ix in np.array_split(rng.permutation(len(y)), max(1, int(np.ceil(len(y) / 32)))):
            logits = model.net(torch.from_numpy(x[ix])).squeeze(-1) + torch.from_numpy(base[ix])
            ww = torch.from_numpy(w[ix] * cw[y[ix]])
            loss = (F.binary_cross_entropy_with_logits(logits, torch.from_numpy(y[ix]).float(), reduction='none') * ww).sum() \
                / torch.from_numpy(w[ix]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            batches += 1
        losses.append(total / batches)
    model.training_log = dict(mode=mode, fold=fold, seed=seed, losses=losses, rows=len(y), positives=int(y.sum()))
    return model.eval()


def main():
    if (OUT / 'report.json').exists():
        raise SystemExit('Already evaluated; read report.json.')
    OUT.mkdir(exist_ok=True)
    fr.save(OUT / 'adoption.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), gate=GATE,
                                        declaration_sha256=bd.file_sha(bd.HERE / DECL),
                                        source_sha256=bd.file_sha(bd.HERE / 'routing_improvement_dev.py')))
    torch.set_num_threads(2)
    report = dict(gate=GATE, seeds={})
    logs = []
    for seed in SEEDS:
        rows = pp.load(seed)
        ip.enrich(rows)
        for r in rows:
            if not fr.is_primary(r):
                continue
            for sub, key, name in (('attention_provenance_fp32', 'routing', 'attention_routing'),
                                   ('lookback_capture', 'lookback', 'attention_lookback')):
                with np.load(B_RUN / sub / (r['key'] + '.npz')) as z:
                    if len(r['landmarks']):
                        assert z['indices'].tolist() == [s['index'] for s in r['landmarks']]
                    r[name] = z[key].astype(np.float32).reshape(len(r['landmarks']), 336)
        res = {m: [] for m in METHODS}
        for fold, (fit, cv, test, _) in enumerate(fr.partitions(rows, seed)):
            models = dict(routing=saved_head(ROUTE_DIR[seed] / f'routing_f{fold}.pt', 'routing'),
                          lookback=saved_head(LOOK_DIR / f's{seed}_f{fold}.pt', 'lookback'))
            for c in CANDIDATES:
                models[c] = train(fit, fold, c, seed * 100 + fold)
                logs.append(models[c].training_log)
            test = [r for r in test if fr.is_primary(r)]
            for m in METHODS:
                rule = cal.choose_threshold(cv, [ip.risk(models[m], r, fold) for r in cv], target=.08)
                res[m].extend(fr.output(r, ip.risk(models[m], r, fold), rule, seed) for r in test)
            print(f'seed {seed} fold {fold} done', flush=True)
        s = {m: fr.summary(v) for m, v in res.items()}
        report['seeds'][seed] = dict(
            detection={m: s[m]['detection'] for m in METHODS},
            pooled_fpr={m: s[m]['pooled_problem_fpr'] for m in METHODS},
            auroc={m: s[m]['auroc'] for m in METHODS},
            ci95_vs_lookback={m: fr.paired_ci(res[m], res['lookback']) for m in METHODS if m != 'lookback'})
        fr.save(OUT / f'outcomes_s{seed}.json', res)
        fr.save(OUT / 'training.json', logs)
        print(seed, json.dumps(report['seeds'][seed]['detection']), flush=True)
    seeds = list(report['seeds'].values())
    verdict = {}
    for c in ('routing',) + CANDIDATES:
        d = [v['detection'][c] - v['detection']['lookback'] for v in seeds]
        fpr = [v['pooled_fpr'][c] for v in seeds]
        verdict[c] = dict(gain_by_seed=d, mean_gain=float(np.mean(d)), max_fpr=max(fpr),
                          passed=bool(np.mean(d) >= GATE['min_mean_gain_over_lookback'] and min(d) > 0
                                      and max(fpr) <= GATE['max_fpr']) if c != 'routing' else None)
    passing = [c for c in CANDIDATES if verdict[c]['passed']]
    report.update(verdict=verdict, carried=max(passing, key=lambda c: verdict[c]['mean_gain']) if passing else None)
    fr.save(OUT / 'report.json', report)
    print(json.dumps(dict(verdict=verdict, carried=report['carried']), indent=1))


if __name__ == '__main__':
    main()
