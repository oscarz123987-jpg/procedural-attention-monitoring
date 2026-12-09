"""Weakness #16: text-checker reference numbers on the fresh Temporal-C and Temporal-D test answers.

Descriptive only, computed after both once-only tests were completed. Nothing is fitted or tuned; no detector,
threshold or claim changes. Two deterministic checkers that read the written text and the prompt:
  - operation guard (Codex's operation_guard_audit.alerts, unchanged): flags a step line once its written
    operation symbol and operand are complete and differ from that step's instruction;
  - exact recomputation (verifier ceiling): flags at the first written token that differs from the correct
    computation (the labelled global onset token).
Each counts as caught if it flags before the answer's last content token (same before-completion rule as the
detectors). False alarms = correct-answer problems where it flags.

    python checker_reference.py
"""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import bench_data as bd                       # noqa: E402
import final_development_run as fr            # noqa: E402
from operation_guard_audit import alerts      # noqa: E402

RUNS = {'temporal_C': (HERE.parent / 'bench_runs' / 'temporal_C_fresh', 'temporal_c_study'),
        'temporal_D': (HERE.parent / 'bench_runs' / 'temporal_D_fresh', 'temporal_d_study')}


def guard_token(q):
    last = max((i for i, (a, b) in enumerate(q['token_spans']) if b > a), default=-1)
    for i, (_, end) in enumerate(q['token_spans']):
        if alerts(q['problem'], q['text'][:end]):
            return i if i < last else None
    return None


def main():
    report = {}
    for name, (run, sub) in RUNS.items():
        outs = json.loads((run / sub / 'test_outcomes.json').read_text())
        recs = {q['key']: q for q in bd.load_outputs(run, 'test', purpose='weakness16_checker_reference_descriptive')}
        base = {o['key']: o for o in outs['routing']}
        rows = {'guard': [], 'recompute': []}
        for key, o in base.items():
            q = recs[key]
            g = guard_token(q)
            onset = o['onset']
            r = onset if onset is not None and onset < o['end'] else None
            for m, t in (('guard', g), ('recompute', r)):
                rows[m].append(dict({k: o[k] for k in ('key', 'group', 'arm', 'wrong', 'weight', 'complete', 'onset', 'end', 'n')},
                                    trigger=t, early=t is not None, score=float(t is not None)))
        res = {}
        for m in ('baseline', 'routing', 'lookback'):
            s = fr.summary(outs[m])
            res[m] = dict(detection=s['detection'], problem_fpr=s['pooled_problem_fpr'])
        for m, rr in rows.items():
            s = fr.summary(rr)
            res[m] = dict(detection=s['detection'], problem_fpr=s['pooled_problem_fpr'],
                          false_alarm_problems=f"{s['false_alarm_groups']}/{s['negative_groups']}")
        late = [o for o in base.values() if o['wrong'] and o['onset'] is not None and o['end'] - o['onset'] <= 3]
        res['late_caught'] = {m: sum(r['early'] for r in rows[m] if r['key'] in {o['key'] for o in late}) for m in rows}
        res['late_caught'].update({m: sum(o['early'] for o in outs[m] if o['key'] in {x['key'] for x in late}) for m in ('baseline', 'routing', 'lookback')})
        res['n_wrong'] = sum(o['wrong'] for o in base.values())
        res['n_late'] = len(late)
        report[name] = res
    report['note'] = 'Descriptive, computed after both once-only tests; deterministic checkers, nothing fitted or tuned.'
    (HERE / 'checker_reference_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
