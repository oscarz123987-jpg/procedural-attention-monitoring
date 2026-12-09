"""Temporal-C once-only study. Protocol: TEMPORAL_C_STUDY_PROTOCOL.md. Steps, in order (each refuses to run early):

    python temporal_c_study.py train_j3            # exploratory J3 heads from Temporal-B development (no Temporal-C)
    python temporal_c_study.py selftest_capture    # recompute features for saved Temporal-B trajectories
    python temporal_c_study.py selftest            # reproduce Temporal-B frozen outcomes and saved features
    python temporal_c_study.py freeze              # hash protocol, sources, all heads; unseal calibration
    python temporal_c_study.py capture calibration
    python temporal_c_study.py calibrate           # thresholds fixed + hashed; unseal test
    python temporal_c_study.py capture test
    python temporal_c_study.py test                # Part D, once only; saves test risks
    python temporal_c_study.py plan                # Part R plan from frozen risks, hashed before any repair
    python temporal_c_study.py preflight
    python temporal_c_study.py repair [--max-minutes N]   # resumable; writes the Part R report when complete
"""
import collections
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import attention_confirmation as ac
import bench_data as bd
import collection_a_confirmation as cac
import final_development_run as fr
import final_revision_calibration as cal
import followup_studies as fs
import instruction_innovation_pilot as ip
import midline_routing_dev as md
import multistep_bench as mb
import paired_propagation_pilot as pp
import routing_improvement_dev as rid
from bench_collect import finished
from rthd_propagation import rolling

HERE = bd.HERE
B_RUN = ac.RUN
C_RUN = HERE / 'bench_runs' / 'temporal_C_fresh'
OUT = C_RUN / 'temporal_c_study'
CAP = C_RUN / 'study_capture'
J3_DIR = B_RUN / 'j3_heads'
PROTOCOL = 'TEMPORAL_C_STUDY_PROTOCOL.md'
METHODS = ('baseline', 'routing', 'lookback', 'J3')
SEEDS, FOLDS = (7, 42, 137), range(5)
BUDGETS = (40, 80)
CAP_TOKENS = 164
LINE = re.compile(r'(?m)^Step\s+(\d+):[^\n]*(?:\n|$)')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def in_scope(q):
    return q['problem']['family'] == 'chain' and q['arm']['arm'] in ('clean', 'irrelevant')


def wrong(q):
    return not (q['label']['complete'] and q['label']['final_state_correct'])


# ------------------------------------------------------------------ J3 heads (Temporal-B development only)
def dev_rows(seed):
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
    return rows


def train_j3():
    if J3_DIR.exists():
        raise SystemExit('J3 heads exist; preserve them.')
    J3_DIR.mkdir()
    torch.set_num_threads(2)
    for seed in SEEDS:
        rows = dev_rows(seed)
        for fold, (fit, _, _, _) in enumerate(fr.partitions(rows, seed)):
            m = rid.train(fit, fold, 'J3', seed * 100 + fold)
            torch.save(dict(state=m.state_dict(), mean=torch.from_numpy(m.mu), scale=torch.from_numpy(m.sd),
                            d=int(m.mu.shape[0]), seed=seed * 100 + fold), J3_DIR / f's{seed}_f{fold}.pt')
            log('J3 head', seed, fold)
    fr.save(J3_DIR / 'sha256.json', {p.name: bd.file_sha(p) for p in sorted(J3_DIR.glob('*.pt'))})


def j3_heads():
    out = []
    for seed in SEEDS:
        for fold in FOLDS:
            s = torch.load(J3_DIR / f's{seed}_f{fold}.pt', weights_only=True)
            h = rid.Cand(s['d'], 'J3', s['mean'].numpy(), s['scale'].numpy(), s['seed'])
            h.load_state_dict(s['state'])
            out.append(h.eval())
    return out


def ensemble():
    return list(zip(ac.models(), fs.lookback_heads(), j3_heads()))


# ------------------------------------------------------------------ feature capture (one fp32 eager replay)
def load_model(dtype=torch.float32, eager=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ['HF_HUB_OFFLINE'] = '1'
    name = bd.load_items(B_RUN)[0]['model']
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    kw = dict(attn_implementation='eager') if eager else {}
    model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=dtype, **kw).eval()
    return tok, model


def features(tok, model, run, role, q):
    _, p = bd.out_paths(run, dict(role=role, problem=q['problem'], arm=q['arm']))
    with np.load(p) as z:
        ids, plen = z['all_ids'], int(z['prompt_len'])
    lms = pp.landmarks(q)
    if not lms:
        return np.zeros((0, 336), np.float32), np.zeros((0, 336), np.float32), lms
    prompt = tok.decode(ids[:plen].tolist(), skip_special_tokens=False)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    assert enc['input_ids'] == ids[:plen].tolist(), 'Prompt token round-trip failed'
    spans = enc['offset_mapping'] + [[a + len(prompt), b + len(prompt)] for a, b in q['token_spans']]
    with torch.no_grad():
        result = model.model(input_ids=torch.tensor(ids[None, :], dtype=torch.long), use_cache=False, output_attentions=True)
    routing, _ = md.routing_features(result, prompt, plen, ids, q, lms, spans)
    del result
    lookback = fs.lookback_features(model, q, ids, plen, lms)
    return routing, lookback, lms


# ------------------------------------------------------------------ risks
def compute(run, role, purpose, members=None, cap_dir=None):
    torch.set_num_threads(2)
    members = members or ensemble()
    cap_dir = cap_dir or CAP
    records = sorted([q for q in bd.load_outputs(run, role, purpose=purpose) if in_scope(q)], key=lambda q: q['key'])
    sizes = collections.Counter(q['arm']['group_id'] for q in records)
    rows, risks = [], {m: [] for m in METHODS}
    for q in records:
        _, p = bd.out_paths(run, dict(role=role, problem=q['problem'], arm=q['arm']))
        with np.load(p) as z:
            h = z['states'].astype(np.float32)
        n = len(h)
        lm = pp.landmarks(q)
        r = dict(key=q['key'], group=q['arm']['group_id'], family='chain', arm=q['arm']['arm'], n=n,
                 end=max(i for i, (a, b) in enumerate(q['token_spans']) if b > a), complete=q['label']['complete'],
                 wrong=wrong(q), onset=(q['token_states']['global'] or {}).get('onset_token'),
                 weight=1. / sizes[q['arm']['group_id']], landmarks=lm, prior=ac.prior(q['problem'], lm))
        with np.load(cap_dir / (q['key'] + '.npz')) as z:
            assert z['indices'].tolist() == [s['index'] for s in lm]
            r['attention_routing'] = z['routing'].astype(np.float32).reshape(len(lm), 336)
            r['attention_lookback'] = z['lookback'].astype(np.float32).reshape(len(lm), 336)
        pool = torch.from_numpy(rolling(h.reshape(n, -1), 8))
        acc = {m: np.zeros(n, np.float64) for m in METHODS}
        for (b, heads), lh, jh in members:
            with torch.no_grad():
                raw = b.mlp(pool)
                base = (raw[:, 1] - raw[:, 0]).numpy()
            for mode in METHODS:
                delta = np.zeros(n, np.float32)
                head = dict(routing=heads['routing'], lookback=lh, J3=jh).get(mode)
                if head is not None and len(lm):
                    for s, value in zip(lm, head.values(r)):
                        delta[s['index']:] = value
                acc[mode] += torch.sigmoid(torch.from_numpy(base + delta)).numpy()
        for mode in METHODS:
            risks[mode].append(acc[mode] / len(members))
        rows.append({k: r[k] for k in ('key', 'group', 'family', 'arm', 'n', 'end', 'complete', 'wrong', 'onset', 'weight')})
    return rows, risks


# ------------------------------------------------------------------ bookkeeping
def frozen():
    p = C_RUN / 'FROZEN.json'
    return json.loads(p.read_text()) if p.exists() else None


def manifest():
    m = dict(ac.manifest())
    for p in sorted((fs.OUT / 'lookback_heads').glob('*.pt')) + sorted(J3_DIR.glob('*.pt')):
        m[str(p.relative_to(HERE))] = bd.file_sha(p)
    for n in (PROTOCOL, 'temporal_c_study.py', 'midline_routing_dev.py', 'followup_studies.py', 'routing_improvement_dev.py',
              'collection_a_confirmation.py', 'attention_confirmation.py', 'final_revision_calibration.py',
              'final_development_run.py', 'bench_collect.py', 'multistep_bench.py', 'bench_data.py'):
        m[n] = bd.file_sha(HERE / n)
    return m


def verify():
    if manifest() != json.loads((OUT / 'manifest.json').read_text()):
        raise SystemExit('Protocol, source or weights changed since freeze.')


# ------------------------------------------------------------------ steps
def selftest():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    # (a) frozen Temporal-B test outcomes reproduced through this script's risk path (routing, baseline)
    saved = json.loads((B_RUN / 'attention_independent_confirmation' / 'test_outcomes.json').read_text())
    rules = json.loads((B_RUN / 'attention_independent_confirmation' / 'thresholds.json').read_text())
    ac.verify()
    rows, risks = compute(B_RUN, 'test', 'temporal_c_selftest_reproduce_temporal_b', cap_dir=OUT / 'selftest_b_capture')
    bad = 0
    for m in ('baseline', 'routing'):
        ref = {o['key']: o for o in saved[m]}
        for r, rk in zip(rows, risks[m]):
            o = fr.output(r, rk, rules[m], 0)
            bad += o['trigger'] != ref[r['key']]['trigger'] or abs(o['score'] - ref[r['key']]['score']) > 1e-6
    rep['temporal_b_outcome_mismatches'] = int(bad)
    rep.update(json.loads((OUT / 'selftest_capture.json').read_text()))
    print('outcome mismatches', bad, flush=True)
    rep['passed'] = rep['temporal_b_outcome_mismatches'] == 0 and rep['routing_max_abs_diff'] <= 1e-3 \
        and rep['lookback_max_abs_diff'] <= 1e-3
    fr.save(OUT / 'selftest.json', rep)
    print('selftest', 'PASSED' if rep['passed'] else 'FAILED', json.dumps(rep))


def selftest_capture():
    """Recapture all Temporal-B test trajectories here (needed by selftest (a)) and compare with saved features."""
    OUT.mkdir(parents=True, exist_ok=True)
    tok, model = load_model()
    torch.set_num_threads(2)
    dest = OUT / 'selftest_b_capture'
    rdiff, ldiff = 0., 0.
    recs = sorted([q for q in bd.load_outputs(B_RUN, 'test', purpose='temporal_c_selftest_capture') if in_scope(q)],
                  key=lambda q: q['key'])
    for i, q in enumerate(recs):
        path = dest / (q['key'] + '.npz')
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        lms = pp.landmarks(q)
        with np.load(B_RUN / 'attention_confirmation_capture' / (q['key'] + '.npz')) as z:
            saved = z['routing'].astype(np.float32).reshape(len(lms), 336)
        if i < 20:
            routing, _, _ = features(tok, model, B_RUN, 'test', q)
            rdiff = max(rdiff, float(np.abs(saved - routing).max()) if len(lms) else 0.)
        # Lookback for B test was never saved; store the saved routing so (a) tests the frozen path exactly.
        np.savez_compressed(path, routing=saved, lookback=np.zeros_like(saved), indices=np.array([s['index'] for s in lms]))
        if i % 40 == 0:
            log('selftest capture', i, len(recs), 'routing max diff so far', rdiff)
    dev = sorted([q for q in bd.load_outputs(B_RUN, 'dev', purpose='temporal_c_selftest_lookback') if in_scope(q)],
                 key=lambda q: q['key'])[:20]
    for q in dev:
        _, lookback, lms = features(tok, model, B_RUN, 'dev', q)
        with np.load(B_RUN / 'lookback_capture' / (q['key'] + '.npz')) as z:
            saved = z['lookback'].astype(np.float32).reshape(len(lms), 336)
        ldiff = max(ldiff, float(np.abs(saved - lookback).max()) if len(lms) else 0.)
    fr.save(OUT / 'selftest_capture.json', dict(routing_max_abs_diff=rdiff, lookback_max_abs_diff=ldiff,
                                                routing_compared='first 20 B test trajectories', lookback_compared='first 20 B dev trajectories'))
    log('capture selftest', rdiff, ldiff)


def freeze():
    if frozen() is not None:
        raise SystemExit('Temporal-C already frozen; preserve it.')
    st = json.loads((OUT / 'selftest.json').read_text())
    if not st['passed']:
        raise SystemExit('Selftest must pass first.')
    ac.verify()
    m = manifest()
    fr.save(OUT / 'manifest.json', m)
    fr.save(OUT / 'adoption.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), protocol=PROTOCOL,
                                        protocol_sha256=bd.file_sha(HERE / PROTOCOL), manifest_sha256=bd.sha(m),
                                        machine='cloud Linux CPU', torch=torch.__version__))
    fr.save(C_RUN / 'FROZEN.json', dict(frozen_detector_sha256=bd.sha(m), unsealed_roles=['calibration'],
                                        study='temporal_c_study', protocol_sha256=bd.file_sha(HERE / PROTOCOL)))
    print('Frozen. Temporal-C calibration unsealed; test sealed.')


def capture(role):
    verify()
    f = frozen()
    if f is None or role not in f['unsealed_roles']:
        raise SystemExit(f'{role} is not unsealed.')
    tok, model = load_model()
    torch.set_num_threads(2)
    recs = sorted([q for q in bd.load_outputs(C_RUN, role, purpose='temporal_c_capture_' + role) if in_scope(q)],
                  key=lambda q: q['key'])
    start, done = time.monotonic(), 0
    for q in recs:
        path = CAP / (q['key'] + '.npz')
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        routing, lookback, lms = features(tok, model, C_RUN, role, q)
        np.savez_compressed(path, routing=routing, lookback=lookback, indices=np.array([s['index'] for s in lms]))
        done += 1
        if done % 50 == 0:
            log(f'{role}: {done}/{len(recs)}, {(time.monotonic() - start) / done:.2f}s each')
    log(f'{role} capture complete ({len(recs)})')


def calibrate():
    verify()
    f = frozen()
    if f is None or f['unsealed_roles'] != ['calibration']:
        raise SystemExit('Calibrate runs once, after freeze and before test is unsealed.')
    rows, risks = compute(C_RUN, 'calibration', 'temporal_c_calibration')
    rules = {m: cac.matched_threshold(rows, risks[m]) for m in METHODS}
    fr.save(OUT / 'thresholds.json', rules)
    fr.save(OUT / 'calibration_counts.json', dict(trajectories=len(rows), groups=len({r['group'] for r in rows}),
                                                  correct=sum(not r['wrong'] for r in rows), wrong=sum(r['wrong'] for r in rows)))
    f.update(unsealed_roles=['calibration', 'test'], thresholds_sha256=bd.file_sha(OUT / 'thresholds.json'))
    fr.save(C_RUN / 'FROZEN.json', f)
    print(json.dumps({m: dict(fa=r['false_alarm_groups'], n=r['n_negative_groups'], k=r['k_allowed']) for m, r in rules.items()}))


def auroc(rows, scores):
    return float(roc_auc_score([r['wrong'] for r in rows], scores, sample_weight=[r['weight'] for r in rows]))


def auroc_ci(rows, a, b, n=2000):
    groups = sorted({r['group'] for r in rows})
    gi = collections.defaultdict(list)
    for i, r in enumerate(rows):
        gi[r['group']].append(i)
    rng = np.random.default_rng(0)
    y = np.array([r['wrong'] for r in rows])
    w = np.array([r['weight'] for r in rows])
    a, b = np.array(a), np.array(b)
    draws = []
    for _ in range(n):
        ix = np.concatenate([gi[groups[j]] for j in rng.integers(0, len(groups), len(groups))])
        if len(set(y[ix])) < 2:
            continue
        draws.append(roc_auc_score(y[ix], a[ix], sample_weight=w[ix]) - roc_auc_score(y[ix], b[ix], sample_weight=w[ix]))
    return [float(v) for v in np.quantile(draws, [.025, .975])]


def test():
    verify()
    f = frozen()
    if (OUT / 'test_report.json').exists():
        raise SystemExit('Once-only test already evaluated; read test_report.json.')
    if f.get('thresholds_sha256') != bd.file_sha(OUT / 'thresholds.json'):
        raise SystemExit('Thresholds missing or changed.')
    rules = json.loads((OUT / 'thresholds.json').read_text())
    rows, risks = compute(C_RUN, 'test', 'temporal_c_once_only_test')
    np.savez_compressed(OUT / 'test_risks.npz', keys=np.array([r['key'] for r in rows]),
                        **{f'{m}_{i}': v for m in METHODS for i, v in enumerate(risks[m])})
    res = {m: [fr.output(r, rk, rules[m], 0) for r, rk in zip(rows, risks[m])] for m in METHODS}
    summ = {m: fr.summary(v) for m, v in res.items()}
    for m in METHODS:
        for arm in ('clean', 'irrelevant'):
            sub = [o for o in res[m] if o['arm'] == arm and o['wrong']]
            summ[m][f'detected_{arm}'] = f"{sum(o['early'] for o in sub)}/{len(sub)}"
    det = {m: summ[m]['detection'] for m in METHODS}
    fpr = {m: summ[m]['pooled_problem_fpr'] for m in METHODS}

    def contrast(a, b):
        ci = fr.paired_ci(res[a], res[b])
        return dict(diff=det[a] - det[b], ci95=ci)
    rep = dict(study='temporal_c_study', methods=summ, detection=det, pooled_problem_fpr=fpr,
               D1_routing_minus_baseline=contrast('routing', 'baseline'), D2_lookback_minus_baseline=contrast('lookback', 'baseline'),
               D3_routing_minus_lookback=contrast('routing', 'lookback'), D5_J3_minus_lookback_exploratory=contrast('J3', 'lookback'))
    sc = {m: [o['score'] for o in res[m]] for m in METHODS}
    rep['auroc'] = {m: auroc(rows, sc[m]) for m in METHODS}
    rep['D4_auroc_routing_minus_lookback'] = dict(diff=rep['auroc']['routing'] - rep['auroc']['lookback'],
                                                 ci95=auroc_ci(rows, sc['routing'], sc['lookback']))
    d1 = rep['D1_routing_minus_baseline']
    rep['D1_replicated'] = bool(d1['diff'] > 0 and d1['ci95'][0] > 0 and fpr['routing'] <= .10)
    d2 = rep['D2_lookback_minus_baseline']
    rep['D2_replicated'] = bool(d2['diff'] > 0 and d2['ci95'][0] > 0 and fpr['lookback'] <= .10)
    d3 = rep['D3_routing_minus_lookback']['ci95']
    rep['D3_verdict'] = 'routing better' if d3[0] > 0 else 'lookback better' if d3[1] < 0 else 'tie'
    d4 = rep['D4_auroc_routing_minus_lookback']['ci95']
    rep['D4_verdict'] = 'routing higher' if d4[0] > 0 else 'lookback higher' if d4[1] < 0 else 'tie'
    fr.save(OUT / 'test_outcomes.json', res)
    fr.save(OUT / 'test_report.json', rep)
    print(json.dumps({k: rep[k] for k in ('detection', 'pooled_problem_fpr', 'auroc', 'D1_routing_minus_baseline', 'D1_replicated',
                                          'D2_lookback_minus_baseline', 'D2_replicated', 'D3_routing_minus_lookback', 'D3_verdict',
                                          'D4_auroc_routing_minus_lookback', 'D4_verdict', 'D5_J3_minus_lookback_exploratory')}, indent=1))


# ------------------------------------------------------------------ Part R
def lines(q):
    return [(int(m.group(1)), m.start(), m.end()) for m in LINE.finditer(q['text']) if int(m.group(1)) >= 2]


def step_before(q, token):
    ls = lines(q)
    if not ls:
        return 2
    char = q['token_spans'][token][0] if token is not None else 0
    done = [k for k, a, b in ls if b <= char]
    return done[-1] if done else ls[0][0]


def peak_token(risk, end):
    best, arg = -np.inf, None
    for t in range(2, end + 1):
        v = float(np.min(risk[t - 2:t + 1]))
        if v > best:
            best, arg = v, t
    return arg


def plan():
    verify()
    if not (OUT / 'test_report.json').exists():
        raise SystemExit('Run test first.')
    if (OUT / 'repair_plan.json').exists():
        raise SystemExit('Plan exists; preserve it.')
    rules = json.loads((OUT / 'thresholds.json').read_text())
    z = np.load(OUT / 'test_risks.npz')
    keys = z['keys'].tolist()
    recs = {q['key']: q for q in bd.load_outputs(C_RUN, 'test', purpose='temporal_c_repair_plan') if in_scope(q)}
    entries = []
    for i, key in enumerate(keys):
        q = recs[key]
        end = max(j for j, (a, b) in enumerate(q['token_spans']) if b > a)
        e = dict(key=key)
        for m in ('routing', 'baseline', 'lookback'):
            risk = z[f'{m}_{i}']
            trig = fr.trigger(risk, end, rules[m])
            e[m + '_score'] = float(np.max(risk[:end + 1]))
            e[m + '_step'] = step_before(q, trig if trig is not None else peak_token(risk, end))
        _, p = bd.out_paths(C_RUN, dict(role='test', problem=q['problem'], arm=q['arm']))
        with np.load(p) as zz:
            probs = zz['p_chosen'].astype(float)
        conf = []
        for k, a, b in lines(q):
            ix = [j for j, (x, y) in enumerate(q['token_spans']) if y > a and x < b]
            conf.append((float(np.mean(probs[ix])) if ix else 1., k))
        e['confidence'], e['confidence_step'] = min(conf) if conf else (1., 2)
        entries.append(e)
    rng = np.random.default_rng(20261013)
    order = rng.permutation(len(entries))
    rand = [(entries[j]['key'], int(rng.choice([k for k, _, _ in lines(recs[entries[j]['key']])] or [2]))) for j in order]
    policies = {m: [(e['key'], e[m + '_step']) for e in sorted(entries, key=lambda e: (-e[m + '_score'], e['key']))]
                for m in ('routing', 'baseline', 'lookback')}
    policies['confidence'] = [(e['key'], e['confidence_step']) for e in sorted(entries, key=lambda e: (e['confidence'], e['key']))]
    policies['random'] = rand
    oracle = []
    for key in keys:
        q = recs[key]
        st = (q['token_states']['global'] or {}).get('onset_step')
        if wrong(q) and st is not None and st >= 2:
            oracle.append((key, st))
    requests = sorted(set(tuple(x) for p in policies.values() for x in p[:max(BUDGETS)]) | set(tuple(x) for x in oracle))
    fr.save(OUT / 'repair_plan.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), budgets=BUDGETS,
                                           policies={m: p[:max(BUDGETS)] for m, p in policies.items()}, oracle_step=oracle,
                                           requests=requests, cap=CAP_TOKENS))
    fr.save(OUT / 'repair_selection_features.json', entries)
    f = frozen()
    f['repair_plan_sha256'] = bd.file_sha(OUT / 'repair_plan.json')
    fr.save(C_RUN / 'FROZEN.json', f)
    print(json.dumps(dict(requests=len(requests), oracle=len(oracle))))


def reminder(problem, k):
    return f'\n\nReminder: in Step {k}, apply Operation {k} exactly: {mb.render(problem["steps"][k - 1])}.'


def cut_point(text, k):
    for m in re.finditer(r'(?m)^[ \t]*Step[ \t]+(\d+)[ \t]*:', text):
        if int(m.group(1)) >= k:
            return m.start()
    return len(text)


def generator():
    from transformers import StoppingCriteria, StoppingCriteriaList
    tok, model = load_model(dtype='auto', eager=False)
    torch.set_num_threads(2)
    eos = model.generation_config.eos_token_id

    def generate(q, k, with_reminder):
        kept = q['text'][:cut_point(q['text'], k)]
        prompt = q['arm']['prompt'] + (reminder(q['problem'], k) if with_reminder else '')
        chat = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=False, add_generation_prompt=True) \
            + q['arm']['prefill'] + kept
        x = tok(chat, return_tensors='pt', add_special_tokens=False)
        n = len(q['problem']['steps'])

        class Stop(StoppingCriteria):
            def __call__(self, ids, scores, **kw):
                return finished(kept + tok.decode(ids[0, x['input_ids'].shape[1]:], skip_special_tokens=True), n)
        with torch.inference_mode():
            out = model.generate(**x, max_new_tokens=CAP_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=1.0, pad_token_id=tok.eos_token_id, eos_token_id=eos,
                                 stopping_criteria=StoppingCriteriaList([Stop()]))
        text = kept + tok.decode(out[0, x['input_ids'].shape[1]:], skip_special_tokens=True)
        lab = mb.label(q['problem'], q['arm'], text)
        return dict(text=text, complete=lab['complete'], final_correct=bool(lab['complete'] and lab['final_state_correct']),
                    tokens=int(out.shape[1] - x['input_ids'].shape[1]))
    return generate


def check_plan():
    verify()
    if frozen().get('repair_plan_sha256') != bd.file_sha(OUT / 'repair_plan.json'):
        raise SystemExit('Repair plan missing or changed.')
    return json.loads((OUT / 'repair_plan.json').read_text())


def preflight():
    p = check_plan()
    recs = {q['key']: q for q in bd.load_outputs(C_RUN, 'test', purpose='temporal_c_repair_preflight')}
    gen = generator()
    rows = []
    for key, k in p['requests'][:20]:
        q = recs[key]
        plain = gen(q, k, False)
        rows.append(dict(key=key, step=k, reproduces=plain['text'].strip() == q['text'].strip()))
        log(json.dumps(rows[-1]))
    ok = sum(r['reproduces'] for r in rows) >= 18
    fr.save(OUT / 'preflight.json', dict(rows=rows, passed=ok))
    print('preflight', 'PASSED' if ok else 'FAILED')


def repair(minutes):
    p = check_plan()
    if not json.loads((OUT / 'preflight.json').read_text())['passed']:
        raise SystemExit('Preflight failed; run Part R on the Mac instead.')
    recs = {q['key']: q for q in bd.load_outputs(C_RUN, 'test', purpose='temporal_c_repair')}
    path = OUT / 'repairs.json'
    cache = json.loads(path.read_text()) if path.exists() else {}
    gen = generator()
    start = time.monotonic()
    for key, k in p['requests']:
        ck = f'{key}::step{k}'
        if ck in cache:
            continue
        if time.monotonic() - start > minutes * 60:
            print('time limit; rerun to resume')
            return
        q = recs[key]
        r = gen(q, k, True)
        r.update(key=key, step=k, original_correct=not wrong(q), changed=r['text'].strip() != q['text'].strip())
        cache[ck] = r
        fr.save(path, cache)
        if len(cache) % 20 == 0:
            log(f'{len(cache)}/{len(p["requests"])} repairs')
    summarize(p, cache, recs)


def summarize(p, cache, recs):
    test = [q for q in recs.values() if in_scope(q)]
    n_wrong = sum(wrong(q) for q in test)
    groups = sorted({q['arm']['group_id'] for q in test})
    gid = {q['key']: q['arm']['group_id'] for q in test}
    rows, per = [], {}
    for budget in p['budgets']:
        for m, pairs in p['policies'].items():
            s = [cache[f'{k}::step{st}'] for k, st in pairs[:budget]]
            fixed = sum(not r['original_correct'] and r['final_correct'] for r in s)
            spoiled = sum(r['original_correct'] and not r['final_correct'] for r in s)
            rows.append(dict(policy=m, calls=budget, fixed=fixed, spoiled=spoiled, net_fixed=fixed - spoiled,
                             wrong_selected=sum(not r['original_correct'] for r in s), changed=sum(r['changed'] for r in s),
                             generated_tokens=sum(r['tokens'] for r in s), wrong_remaining=n_wrong - fixed + spoiled))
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
    r1 = contrasts['routing_minus_baseline_at_80']
    rep = dict(original_wrong=n_wrong, results=rows, contrasts=contrasts,
               oracle_ceiling=dict(calls=len(o), fixed=sum(r['final_correct'] for r in o)),
               R1_confirmed=bool(r1['net_fix_diff'] > 0 and r1['ci95'][0] > 0))
    fr.save(OUT / 'repair_report.json', rep)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    steps = dict(train_j3=train_j3, selftest_capture=selftest_capture, selftest=selftest, freeze=freeze,
                 calibrate=calibrate, test=test, plan=plan, preflight=preflight)
    if a and a[0] in steps and len(a) == 1:
        steps[a[0]]()
    elif a[:1] == ['capture'] and len(a) == 2 and a[1] in ('calibration', 'test'):
        capture(a[1])
    elif a[:1] == ['repair']:
        repair(float(a[2]) if len(a) == 3 and a[1] == '--max-minutes' else 600)
    else:
        raise SystemExit(__doc__)
