"""8-step chain study. Protocol: CHAIN8_STUDY_PROTOCOL.md. Reuses temporal_c_study.py unchanged, pointed at
bench_runs/chain8_fresh, with its own calibration (1% and 5% rules) and once-only test.

    python chain8_study.py selftest_capture | selftest | freeze | capture calibration | calibrate | capture test | test
"""
import json
import sys

import bench_data as bd
import collection_a_confirmation as cac
import final_development_run as fr
import temporal_c_study as tcs

HERE = bd.HERE
RUN = HERE / 'bench_runs' / 'chain8_fresh'
tcs.C_RUN = RUN
tcs.OUT = RUN / 'chain8_study'
tcs.CAP = RUN / 'study_capture'
tcs.PROTOCOL = 'CHAIN8_STUDY_PROTOCOL.md'
tcs.METHODS = ('baseline', 'routing', 'lookback')
OUT = tcs.OUT
_c_manifest = tcs.manifest


def manifest():
    m = _c_manifest()
    for n in ('chain8_study.py', 'prepare_chain8.py'):
        m[n] = bd.file_sha(HERE / n)
    return m


tcs.manifest = manifest


def calibrate():
    tcs.verify()
    f = tcs.frozen()
    if f is None or f['unsealed_roles'] != ['calibration']:
        raise SystemExit('Calibrate runs once, after freeze and before test is unsealed.')
    rows, risks = tcs.compute(RUN, 'calibration', 'chain8_calibration')
    rules = {p: {m: cac.matched_threshold(rows, risks[m], fpr=fp) for m in tcs.METHODS} for p, fp in (('p1', .01), ('p5', .05))}
    fr.save(OUT / 'thresholds.json', rules)
    fr.save(OUT / 'calibration_counts.json', dict(trajectories=len(rows), groups=len({r['group'] for r in rows}),
                                                  correct_groups=len({r['group'] for r in rows} - {r['group'] for r in rows if r['wrong']}),
                                                  wrong=sum(r['wrong'] for r in rows)))
    f.update(unsealed_roles=['calibration', 'test'], thresholds_sha256=bd.file_sha(OUT / 'thresholds.json'))
    fr.save(RUN / 'FROZEN.json', f)
    print(json.dumps({p: {m: f"{r['false_alarm_groups']}/{r['n_negative_groups']} (k={r['k_allowed']})" for m, r in v.items()} for p, v in rules.items()}))


def test():
    tcs.verify()
    f = tcs.frozen()
    if (OUT / 'test_report.json').exists():
        raise SystemExit('Once-only test already evaluated; read test_report.json.')
    if f.get('thresholds_sha256') != bd.file_sha(OUT / 'thresholds.json'):
        raise SystemExit('Thresholds missing or changed.')
    rules = json.loads((OUT / 'thresholds.json').read_text())
    rows, risks = tcs.compute(RUN, 'test', 'chain8_once_only_test')
    M = tcs.METHODS
    res = {p: {m: [fr.output(r, rk, rules[p][m], 0) for r, rk in zip(rows, risks[m])] for m in M} for p in ('p1', 'p5')}
    sc = {m: [o['score'] for o in res['p1'][m]] for m in M}
    rep = dict(study='chain8_study', n_wrong=sum(r['wrong'] for r in rows), n_answers=len(rows))
    rep['auroc'] = {m: tcs.auroc(rows, sc[m]) for m in M}
    p1 = dict(diff=rep['auroc']['routing'] - rep['auroc']['lookback'], ci95=tcs.auroc_ci(rows, sc['routing'], sc['lookback']))
    rep['P1_auroc_routing_minus_lookback'] = p1
    rep['P1_supported'] = bool(p1['diff'] > 0 and p1['ci95'][0] > 0)
    for p in ('p1', 'p5'):
        s = {m: fr.summary(res[p][m]) for m in M}
        rep[f'{p}_detection'] = {m: s[m]['detection'] for m in M}
        rep[f'{p}_test_fpr'] = {m: dict(rate=s[m]['pooled_problem_fpr'], ci95=s[m]['pooled_fpr_ci95'],
                                        false_alarms=f"{s[m]['false_alarm_groups']}/{s[m]['negative_groups']}") for m in M}
        for a, b in (('routing', 'lookback'), ('routing', 'baseline'), ('lookback', 'baseline')):
            rep[f'{p}_{a}_minus_{b}'] = dict(diff=s[a]['detection'] - s[b]['detection'], ci95=fr.paired_ci(res[p][a], res[p][b]))
    p2 = rep['p1_routing_minus_lookback']
    rep['P2_supported'] = bool(p2['diff'] > 0 and p2['ci95'][0] > 0 and rep['p1_test_fpr']['routing']['rate'] <= .05)
    rep['claim_routing_better_on_8_step'] = rep['P1_supported'] and rep['P2_supported']
    for m in ('routing', 'baseline'):
        rep[f'auroc_{m}_vs_others'] = {o: tcs.auroc_ci(rows, sc[m], sc[o]) for o in M if o != m}
    fr.save(OUT / 'test_outcomes.json', res)
    fr.save(OUT / 'test_report.json', rep)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    steps = dict(selftest_capture=tcs.selftest_capture, selftest=tcs.selftest, freeze=tcs.freeze, calibrate=calibrate, test=test)
    if a and a[0] in steps and len(a) == 1:
        steps[a[0]]()
    elif a[:1] == ['capture'] and len(a) == 2 and a[1] in ('calibration', 'test'):
        tcs.capture(a[1])
    else:
        raise SystemExit(__doc__)
