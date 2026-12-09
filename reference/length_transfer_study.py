"""Length-transfer study (6-step chains). Protocol: LENGTH_TRANSFER_PROTOCOL.md. Reuses temporal_c_study.py
unchanged, pointed at bench_runs/length6_fresh, with its own once-only test report.

    python length_transfer_study.py selftest_capture | selftest | freeze | capture calibration | calibrate |
                                    capture test | test
"""
import json
import sys

import numpy as np

import bench_data as bd
import final_development_run as fr
import temporal_c_study as tcs

HERE = bd.HERE
sys.path.insert(0, str(HERE / 'weakness_resolution_v1'))
from checker_reference import guard_token   # noqa: E402  (operation_guard_audit.alerts, unchanged)

RUN = HERE / 'bench_runs' / 'length6_fresh'
tcs.C_RUN = RUN
tcs.OUT = RUN / 'length_transfer_study'
tcs.CAP = RUN / 'study_capture'
tcs.PROTOCOL = 'LENGTH_TRANSFER_PROTOCOL.md'
tcs.METHODS = ('baseline', 'routing', 'lookback')
OUT = tcs.OUT
_c_manifest = tcs.manifest


def manifest():
    m = _c_manifest()
    for n in ('length_transfer_study.py', 'prepare_length6.py', 'weakness_resolution_v1/operation_guard_audit.py',
              'weakness_resolution_v1/checker_reference.py'):
        m[n] = bd.file_sha(HERE / n)
    return m


tcs.manifest = manifest


def det(rows):
    pos = [o for o in rows if o['wrong']]
    return sum(o['weight'] * o['early'] for o in pos) / sum(o['weight'] for o in pos) if pos else None


def test():
    tcs.verify()
    f = tcs.frozen()
    if (OUT / 'test_report.json').exists():
        raise SystemExit('Once-only test already evaluated; read test_report.json.')
    if f.get('thresholds_sha256') != bd.file_sha(OUT / 'thresholds.json'):
        raise SystemExit('Thresholds missing or changed.')
    rules = json.loads((OUT / 'thresholds.json').read_text())
    rows, risks = tcs.compute(RUN, 'test', 'length6_once_only_test')
    M = tcs.METHODS
    res = {m: [fr.output(r, rk, rules[m], 0) for r, rk in zip(rows, risks[m])] for m in M}
    recs = {q['key']: q for q in bd.load_outputs(RUN, 'test', purpose='length6_once_only_guard')}
    gt = {o['key']: guard_token(recs[o['key']]) for o in res['routing']}
    res['guard'] = [dict(o, trigger=gt[o['key']], early=gt[o['key']] is not None, score=float(gt[o['key']] is not None))
                    for o in res['routing']]
    res['routing+guard'] = [dict(o, trigger=o['trigger'] if o['trigger'] is not None else gt[o['key']],
                                 early=o['early'] or gt[o['key']] is not None) for o in res['routing']]
    res['recompute'] = [dict(o, trigger=o['onset'] if (o['onset'] is not None and o['onset'] < o['end']) else None,
                             early=o['onset'] is not None and o['onset'] < o['end']) for o in res['routing']]
    summ = {m: fr.summary(v) for m, v in res.items()}
    detection = {m: summ[m]['detection'] for m in res}
    fpr = {m: summ[m]['pooled_problem_fpr'] for m in res}
    rep = dict(study='length_transfer_study', detection=detection, pooled_problem_fpr=fpr,
               n_wrong=sum(o['wrong'] for o in res['routing']), methods=summ)
    t1 = dict(diff=detection['routing'] - detection['baseline'], ci95=fr.paired_ci(res['routing'], res['baseline']))
    rep['T1_routing_minus_baseline'] = t1
    rep['T1_supported'] = bool(t1['diff'] > 0 and t1['ci95'][0] > 0 and fpr['routing'] <= .10)
    g1 = dict(diff=detection['routing+guard'] - detection['guard'], ci95=fr.paired_ci(res['routing+guard'], res['guard']))
    rep['G1_routing_plus_guard_minus_guard'] = g1
    rep['G1_supported'] = bool(g1['diff'] > 0 and g1['ci95'][0] > 0 and fpr['routing+guard'] <= .10)
    for a, b in (('lookback', 'baseline'), ('routing', 'lookback')):
        rep[f'{a}_minus_{b}'] = dict(diff=detection[a] - detection[b], ci95=fr.paired_ci(res[a], res[b]))
    missed = {o['key'] for o in res['guard'] if o['wrong'] and not o['early']}
    sub = {m: [o for o in res[m] if o['key'] in missed or not o['wrong']] for m in M}
    rep['guard_missed'] = dict(n=len(missed), detection={m: det(sub[m]) for m in M},
                               G2_routing_minus_baseline=dict(diff=det(sub['routing']) - det(sub['baseline']),
                                                              ci95=fr.paired_ci(sub['routing'], sub['baseline'])) if missed else None)
    late = {o['key'] for o in res['routing'] if o['wrong'] and o['onset'] is not None and o['end'] - o['onset'] <= 3}
    rep['late'] = dict(n=len(late), caught={m: sum(o['early'] for o in res[m] if o['key'] in late) for m in res})
    sc = {m: [o['score'] for o in res[m]] for m in M}
    rep['auroc'] = {m: tcs.auroc(rows, sc[m]) for m in M}
    fr.save(OUT / 'test_outcomes.json', res)
    fr.save(OUT / 'test_report.json', rep)
    print(json.dumps({k: v for k, v in rep.items() if k != 'methods'}, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    steps = dict(selftest_capture=tcs.selftest_capture, selftest=tcs.selftest, freeze=tcs.freeze, calibrate=tcs.calibrate, test=test)
    if a and a[0] in steps and len(a) == 1:
        steps[a[0]]()
    elif a[:1] == ['capture'] and len(a) == 2 and a[1] in ('calibration', 'test'):
        tcs.capture(a[1])
    else:
        raise SystemExit(__doc__)
