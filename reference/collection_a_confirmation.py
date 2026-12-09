"""Collection A prospective confirmation of the frozen routing detector vs the RTHD-style baseline.

Protocol: COLLECTION_A_ROUTING_CONFIRMATION.md. Steps, in order (each refuses to run out of order):

    python collection_a_confirmation.py selftest            # reproduce Temporal-B frozen test outcomes exactly
    python collection_a_confirmation.py freeze              # hash protocol + detector; unseal A calibration only
    python collection_a_confirmation.py capture calibration # fp32 attention replay, chain clean/irrelevant
    python collection_a_confirmation.py calibrate           # fix + hash thresholds; unseal A test
    python collection_a_confirmation.py capture test
    python collection_a_confirmation.py test                # once only

Uses the frozen Temporal-B detectors (attention_confirmation.models) without modification. Writes only to
bench_runs/v3L1_greedy/{FROZEN.json, access_log.jsonl, attention_confirmation_capture/, collection_a_confirmation/}.
"""
import collections
import json
import math
import sys
import time
import types

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import attention_confirmation as ac
import bench_data as bd
import final_development_run as fr
import final_revision_calibration as cal
import paired_propagation_pilot as pp
from rthd_propagation import rolling

A_RUN = bd.HERE / 'bench_runs' / 'v3L1_greedy'
B_RUN = ac.RUN
OUT = A_RUN / 'collection_a_confirmation'
PROTOCOL = 'COLLECTION_A_ROUTING_CONFIRMATION.md'
METHODS = ac.METHODS
PRIMARY_FPR = 0.05


def in_scope(q):
    return q['problem']['family'] == 'chain' and q['arm']['arm'] in ('clean', 'irrelevant')


# ---------------------------------------------------------------- risk computation (frozen inference path)
def compute(run, role, purpose, ensemble=None):
    torch.set_num_threads(2)
    records = [q for q in bd.load_outputs(run, role, purpose=purpose) if in_scope(q)]
    ensemble = ensemble or ac.models()
    sizes = collections.Counter(q['arm']['group_id'] for q in records)
    rows, risks = [], {m: [] for m in METHODS}
    for q in records:
        _, p = bd.out_paths(run, dict(role=role, problem=q['problem'], arm=q['arm']))
        with np.load(p) as z:
            h = z['states'].astype(np.float32)
        n = len(h)
        v = h / np.maximum(np.linalg.norm(h, axis=2, keepdims=True), 1e-8)
        lm = pp.landmarks(q)
        x = np.concatenate([v.reshape(n, -1), (v - v[0]).reshape(n, -1)], 1)[[s['index'] for s in lm]]
        r = dict(key=q['key'], group=q['arm']['group_id'], family='chain', arm=q['arm']['arm'], n=n,
                 end=max(i for i, (a, b) in enumerate(q['token_spans']) if b > a), complete=q['label']['complete'],
                 wrong=not (q['label']['complete'] and q['label']['final_state_correct']),
                 onset=(q['token_states']['global'] or {}).get('onset_token'), weight=1. / sizes[q['arm']['group_id']],
                 x=x, landmarks=lm, prior=ac.prior(q['problem'], lm))
        cap = run / 'attention_confirmation_capture' / (q['key'] + '.npz')
        if not cap.exists():
            raise SystemExit(f'Missing attention capture {cap}; run the capture step first.')
        with np.load(cap) as z:
            assert z['indices'].tolist() == [s['index'] for s in lm] if len(lm) else True
            for mode in ('generic', 'routing'):
                r['attention_' + mode] = z[mode].astype(np.float32)
        pool = torch.from_numpy(rolling(h.reshape(n, -1), 8))
        acc = {m: np.zeros(n, np.float64) for m in METHODS}
        for b, heads in ensemble:
            with torch.no_grad():
                raw = b.mlp(pool)
                base = (raw[:, 1] - raw[:, 0]).numpy()
            for mode in METHODS:
                delta = np.zeros(n, np.float32)
                if mode != 'baseline' and len(lm):
                    for s, value in zip(lm, heads[mode].values(r)):
                        delta[s['index']:] = value
                acc[mode] += torch.sigmoid(torch.from_numpy(base + delta)).numpy()
        for mode in METHODS:
            risks[mode].append(acc[mode] / len(ensemble))
        rows.append({k: r[k] for k in ('key', 'group', 'family', 'arm', 'n', 'end', 'complete', 'wrong', 'onset', 'weight')})
    return rows, risks


def matched_threshold(rows, risk, fpr=PRIMARY_FPR):
    groups = cal.negative_group_strengths(rows, risk)
    vals = sorted(groups.values(), reverse=True)
    k = int(math.floor(fpr * len(vals)))
    theta = float(vals[k]) if k < len(vals) else -math.inf
    alarms = sum(v > theta for v in vals)
    return dict(threshold=theta, no_alert=False, n_negative_groups=len(vals), k_allowed=k, false_alarm_groups=alarms,
                observed_fpr=alarms / len(vals), cp_upper95=cal.cp_upper(alarms, len(vals)), rule='matched_point_5pct')


# ---------------------------------------------------------------- bookkeeping
def frozen():
    p = A_RUN / 'FROZEN.json'
    return json.loads(p.read_text()) if p.exists() else None


def manifest():
    m = ac.manifest()                                   # all Temporal-B weights + inference sources
    for n in (PROTOCOL, 'collection_a_confirmation.py', 'attention_confirmation_capture.py', 'final_revision_calibration.py'):
        m[n] = bd.file_sha(bd.HERE / n)
    return m


def verify():
    expected = json.loads((OUT / 'manifest.json').read_text())
    if manifest() != expected:
        raise SystemExit('Frozen source, protocol or weights changed since freeze.')
    b = json.loads((B_RUN / 'attention_independent_confirmation' / 'manifest.json').read_text())
    if ac.manifest() != b:
        raise SystemExit('Temporal-B frozen detector manifest no longer matches.')


# ---------------------------------------------------------------- steps
def selftest():
    saved = json.loads((B_RUN / 'attention_independent_confirmation' / 'test_outcomes.json').read_text())
    rules = json.loads((B_RUN / 'attention_independent_confirmation' / 'thresholds.json').read_text())
    ac.verify()
    rows, risks = compute(B_RUN, 'test', 'collection_a_selftest_reproduce_temporal_b')
    bad = 0
    for m in METHODS:
        ref = {o['key']: o for o in saved[m]}
        for r, rk in zip(rows, risks[m]):
            o = fr.output(r, rk, rules[m], 0)
            bad += o['trigger'] != ref[r['key']]['trigger'] or abs(o['score'] - ref[r['key']]['score']) > 1e-6
    OUT.mkdir(parents=True, exist_ok=True)
    fr.save(OUT / 'selftest.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), trajectories=len(rows),
                                        mismatches=int(bad), passed=bad == 0))
    print('selftest', 'PASSED' if bad == 0 else f'FAILED ({bad} mismatches)')
    if bad:
        raise SystemExit(1)


def freeze():
    if frozen() is not None:
        raise SystemExit('Collection A already has FROZEN.json; preserve it.')
    st = OUT / 'selftest.json'
    if not st.exists() or not json.loads(st.read_text())['passed']:
        raise SystemExit('Run selftest first; it must pass.')
    ac.verify()
    m = manifest()
    fr.save(OUT / 'manifest.json', m)
    fr.save(OUT / 'adoption.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), protocol=PROTOCOL,
                                        protocol_sha256=bd.file_sha(bd.HERE / PROTOCOL), frozen_detector_sha256=bd.sha(m),
                                        population='chain clean+irrelevant', primary='routing vs baseline at matched 5% calibration FPR'))
    fr.save(A_RUN / 'FROZEN.json', dict(frozen_detector_sha256=bd.sha(m), unsealed_roles=['calibration'],
                                        study='collection_a_routing_confirmation', protocol_sha256=bd.file_sha(bd.HERE / PROTOCOL)))
    print('Frozen. Collection A calibration unsealed; test remains sealed.')


def capture(role):
    verify()
    f = frozen()
    if f is None or role not in f.get('unsealed_roles', []):
        raise SystemExit(f'{role} is not unsealed yet (calibration first: freeze; test: after calibrate).')
    import attention_confirmation_capture as acc
    shim = types.SimpleNamespace(**{k: getattr(bd, k) for k in dir(bd) if not k.startswith('__')})
    shim.load_outputs = lambda run, r, purpose='analysis', with_hidden=False: [
        q for q in bd.load_outputs(run, r, purpose=purpose, with_hidden=with_hidden) if in_scope(q)]
    acc.bd = shim
    acc.RUN = A_RUN
    sys.argv = ['attention_confirmation_capture.py', '--role', role, '--limit', '100000']
    acc.main()


def calibrate():
    verify()
    f = frozen()
    if f is None or f.get('unsealed_roles') != ['calibration']:
        raise SystemExit('Calibrate runs once, after freeze and before test is unsealed.')
    rows, risks = compute(A_RUN, 'calibration', 'collection_a_calibration')
    rules = {}
    for m in METHODS:
        rules[m] = dict(primary=matched_threshold(rows, risks[m]),
                        secondary_cp10=cal.choose_threshold(rows, risks[m], target=.10, conservative=True))
    fr.save(OUT / 'thresholds.json', rules)
    fr.save(OUT / 'calibration_counts.json', dict(trajectories=len(rows), groups=len({r['group'] for r in rows}),
                                                  correct=sum(not r['wrong'] for r in rows), wrong=sum(r['wrong'] for r in rows)))
    f.update(unsealed_roles=['calibration', 'test'], thresholds_sha256=bd.file_sha(OUT / 'thresholds.json'))
    fr.save(A_RUN / 'FROZEN.json', f)
    print(json.dumps({m: dict(primary_fa=r['primary']['false_alarm_groups'], n=r['primary']['n_negative_groups'],
                              cp_fa=r['secondary_cp10']['false_alarm_groups']) for m, r in rules.items()}))
    print('Thresholds fixed and hashed; test unsealed for capture and the once-only evaluation.')


def pauc(rows, key='score'):
    y = [r['wrong'] for r in rows]
    return float(roc_auc_score(y, [r[key] for r in rows], sample_weight=[r['weight'] for r in rows], max_fpr=.1))


def test():
    verify()
    f = frozen()
    if (OUT / 'test_report.json').exists():
        raise SystemExit('Once-only test already evaluated; read test_report.json.')
    if f is None or f.get('thresholds_sha256') != bd.file_sha(OUT / 'thresholds.json'):
        raise SystemExit('Thresholds missing or changed since calibration.')
    rules = json.loads((OUT / 'thresholds.json').read_text())
    rows, risks = compute(A_RUN, 'test', 'collection_a_once_only_test')
    report = dict(study='collection_a_routing_confirmation', scope='Qwen2.5-0.5B arithmetic chain; adapted RTHD, not clinical RTHD.')
    outcomes = {}
    for point in ('primary', 'secondary_cp10'):
        res = {m: [fr.output(r, rk, rules[m][point], 0) for r, rk in zip(rows, risks[m])] for m in METHODS}
        outcomes[point] = res
        summ = {m: fr.summary(rr) for m, rr in res.items()}
        for m in METHODS:
            summ[m]['pauc10'] = pauc(res[m])
            for arm in ('clean', 'irrelevant'):
                sub = [o for o in res[m] if o['arm'] == arm and o['wrong']]
                summ[m][f'detected_{arm}'] = f"{sum(o['early'] for o in sub)}/{len(sub)}"
        comps = {m: fr.paired_ci(res['routing'], res[m]) for m in METHODS if m != 'routing'}
        report[point] = dict(methods=summ, routing_minus=comps)
    p = report['primary']
    diff = p['methods']['routing']['detection'] - p['methods']['baseline']['detection']
    report['primary_difference'] = diff
    report['primary_confirmed'] = bool(diff > 0 and p['routing_minus']['baseline'][0] > 0
                                       and p['methods']['routing']['pooled_problem_fpr'] <= .10)
    fr.save(OUT / 'test_outcomes.json', outcomes)
    fr.save(OUT / 'test_report.json', report)
    print(json.dumps(dict(primary_confirmed=report['primary_confirmed'], difference=diff,
                          interval=p['routing_minus']['baseline'],
                          detection={m: p['methods'][m]['detection'] for m in METHODS},
                          fpr={m: p['methods'][m]['pooled_problem_fpr'] for m in METHODS}), indent=1))


if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else ''
    if step == 'selftest':
        selftest()
    elif step == 'freeze':
        freeze()
    elif step == 'capture' and len(sys.argv) == 3 and sys.argv[2] in ('calibration', 'test'):
        capture(sys.argv[2])
    elif step == 'calibrate':
        calibrate()
    elif step == 'test':
        test()
    else:
        raise SystemExit(__doc__)
