"""Temporal-D once-only study. Protocol: TEMPORAL_D_STUDY_PROTOCOL.md. Reuses temporal_c_study.py unchanged,
pointed at bench_runs/temporal_D_fresh, with its own test report (H1) and repair summary (H2).

    python temporal_d_study.py selftest_capture | selftest | freeze | capture calibration | calibrate |
                               capture test | test | plan | preflight | repair
"""
import collections
import json
import sys

import numpy as np

import bench_data as bd
import final_development_run as fr
import temporal_c_study as tcs

HERE = bd.HERE
D_RUN = HERE / 'bench_runs' / 'temporal_D_fresh'
tcs.C_RUN = D_RUN
tcs.OUT = D_RUN / 'temporal_d_study'
tcs.CAP = D_RUN / 'study_capture'
tcs.PROTOCOL = 'TEMPORAL_D_STUDY_PROTOCOL.md'
tcs.METHODS = ('baseline', 'routing', 'lookback')
tcs.BUDGETS = (120, 240)
OUT = tcs.OUT
_c_manifest = tcs.manifest


def manifest():
    m = _c_manifest()
    for n in ('temporal_d_study.py', 'prepare_temporal_D.py'):
        m[n] = bd.file_sha(HERE / n)
    return m


tcs.manifest = manifest


def late(o):
    return o['wrong'] and o['onset'] is not None and o['end'] - o['onset'] <= 3


def test():
    tcs.verify()
    f = tcs.frozen()
    if (OUT / 'test_report.json').exists():
        raise SystemExit('Once-only test already evaluated; read test_report.json.')
    if f.get('thresholds_sha256') != bd.file_sha(OUT / 'thresholds.json'):
        raise SystemExit('Thresholds missing or changed.')
    rules = json.loads((OUT / 'thresholds.json').read_text())
    rows, risks = tcs.compute(D_RUN, 'test', 'temporal_d_once_only_test')
    M = tcs.METHODS
    np.savez_compressed(OUT / 'test_risks.npz', keys=np.array([r['key'] for r in rows]),
                        **{f'{m}_{i}': v for m in M for i, v in enumerate(risks[m])})
    res = {m: [fr.output(r, rk, rules[m], 0) for r, rk in zip(rows, risks[m])] for m in M}
    summ = {m: fr.summary(v) for m, v in res.items()}
    det = {m: summ[m]['detection'] for m in M}
    fpr = {m: summ[m]['pooled_problem_fpr'] for m in M}
    catch = {m: [o for o in res[m] if not late(o)] for m in M}       # correct answers kept; paired_ci uses wrong only
    lt = {m: [o for o in res[m] if late(o)] for m in M}

    def weighted(rows_):
        pos = [o for o in rows_ if o['wrong']]
        return sum(o['weight'] * o['early'] for o in pos) / sum(o['weight'] for o in pos) if pos else None
    rep = dict(study='temporal_d_study', methods=summ, detection=det, pooled_problem_fpr=fpr,
               n_wrong=sum(o['wrong'] for o in res['routing']), n_late=len(lt['routing']),
               catchable_detection={m: weighted(catch[m]) for m in M},
               late_detection={m: f"{sum(o['early'] for o in lt[m])}/{len(lt[m])}" for m in M})
    h1 = dict(diff=rep['catchable_detection']['routing'] - rep['catchable_detection']['lookback'],
              ci95=fr.paired_ci(catch['routing'], catch['lookback']))
    rep['H1_routing_minus_lookback_catchable'] = h1
    rep['H1_supported'] = bool(h1['diff'] > 0 and h1['ci95'][0] > 0 and fpr['routing'] <= .10)
    for a, b in (('routing', 'baseline'), ('routing', 'lookback'), ('lookback', 'baseline')):
        rep[f'{a}_minus_{b}'] = dict(diff=det[a] - det[b], ci95=fr.paired_ci(res[a], res[b]))
    sc = {m: [o['score'] for o in res[m]] for m in M}
    rep['auroc'] = {m: tcs.auroc(rows, sc[m]) for m in M}
    rep['auroc_routing_minus_lookback'] = dict(diff=rep['auroc']['routing'] - rep['auroc']['lookback'],
                                               ci95=tcs.auroc_ci(rows, sc['routing'], sc['lookback']))
    fr.save(OUT / 'test_outcomes.json', res)
    fr.save(OUT / 'test_report.json', rep)
    print(json.dumps({k: v for k, v in rep.items() if k != 'methods'}, indent=1))


def summarize(p, cache, recs):
    test_ = [q for q in recs.values() if tcs.in_scope(q)]
    n_wrong = sum(tcs.wrong(q) for q in test_)
    groups = sorted({q['arm']['group_id'] for q in test_})
    gid = {q['key']: q['arm']['group_id'] for q in test_}
    rows, per = [], {}
    for budget in p['budgets']:
        for m, pairs in p['policies'].items():
            s = [cache[f'{k}::step{st}'] for k, st in pairs[:budget]]
            fixed = sum(not r['original_correct'] and r['final_correct'] for r in s)
            spoiled = sum(r['original_correct'] and not r['final_correct'] for r in s)
            rows.append(dict(policy=m, calls=budget, fixed=fixed, spoiled=spoiled, net_fixed=fixed - spoiled,
                             wrong_selected=sum(not r['original_correct'] for r in s), changed=sum(r['changed'] for r in s),
                             generated_tokens=sum(r['tokens'] for r in s)))
            v = dict.fromkeys(groups, 0)
            for r in s:
                v[gid[r['key']]] += (not r['original_correct'] and r['final_correct']) - (r['original_correct'] and not r['final_correct'])
            per[(m, budget)] = np.array([v[g] for g in groups], float)
    rng = np.random.default_rng(0)
    contrasts = {}
    for budget in p['budgets']:
        for other in ('baseline', 'lookback', 'confidence', 'random'):
            d = per[('routing', budget)] - per[(other, budget)]
            draws = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(5000)]
            contrasts[f'routing_minus_{other}_at_{budget}'] = dict(net_fix_diff=float(d.sum()),
                                                                   ci95=[float(x) for x in np.quantile(draws, [.025, .975])])
    o = [cache[f'{k}::step{st}'] for k, st in p['oracle_step']]
    h2 = contrasts['routing_minus_baseline_at_240']
    rep = dict(original_wrong=n_wrong, results=rows, contrasts=contrasts,
               oracle_ceiling=dict(calls=len(o), fixed=sum(r['final_correct'] for r in o)),
               H2_supported=bool(h2['net_fix_diff'] > 0 and h2['ci95'][0] > 0))
    fr.save(OUT / 'repair_report.json', rep)
    print(json.dumps(rep, indent=1))


tcs.summarize = summarize

if __name__ == '__main__':
    a = sys.argv[1:]
    steps = dict(selftest_capture=tcs.selftest_capture, selftest=tcs.selftest, freeze=tcs.freeze, calibrate=tcs.calibrate,
                 test=test, plan=tcs.plan, preflight=tcs.preflight)
    if a and a[0] in steps and len(a) == 1:
        steps[a[0]]()
    elif a[:1] == ['capture'] and len(a) == 2 and a[1] in ('calibration', 'test'):
        tcs.capture(a[1])
    elif a[:1] == ['repair']:
        tcs.repair(float(a[2]) if len(a) == 3 and a[1] == '--max-minutes' else 900)
    else:
        raise SystemExit(__doc__)
