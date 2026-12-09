"""Family transfer (Study T) and Lookback Lens comparator (Study L). Protocol: FOLLOWUP_TRANSFER_AND_LOOKBACK.md.

    python followup_studies.py run_all      # freeze, capture, fit, evaluate, in order; resumable until evaluate

or step by step: freeze | capture_routing | capture_lookback | fit_lookback | evaluate.
Writes only under bench_runs/v3L1_greedy/{followup/, attention_confirmation_capture/, lookback_capture/,
FROZEN.json (adds heldout_test after saving a copy), access_log.jsonl} and
bench_runs/temporal_B_fresh/{lookback_capture/, access_log.jsonl}.
"""
import collections
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import attention_confirmation as ac
import attention_provenance_robustness as ar
import bench_data as bd
import collection_a_confirmation as cac
import final_development_run as fr
import final_revision_calibration as cal
import instruction_innovation_pilot as ip
import paired_propagation_pilot as pp
from rthd_propagation import rolling

A_RUN, B_RUN = cac.A_RUN, cac.B_RUN
OUT = A_RUN / 'followup'
PROTOCOL = 'FOLLOWUP_TRANSFER_AND_LOOKBACK.md'
METHODS = ac.METHODS
ALL = METHODS + ('lookback',)
SEEDS, FOLDS = (7, 42, 137), range(5)
SETS = dict(  # name: (run, role, family)
    chain_cal=('A', 'calibration', 'chain'), chain_test=('A', 'test', 'chain'),
    cond_cal=('A', 'calibration', 'conditional'), cond_test=('A', 'test', 'conditional'),
    reg_test=('A', 'heldout_test', 'two_register'), b_dev=('B', 'dev', 'chain'))


def run_of(x):
    return A_RUN if x == 'A' else B_RUN


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ instruction prior (adapted encoding)
def encode(o):
    if not o:
        return None, None
    k = o.get('kind')
    if k in ('add', 'sub', 'mul'):
        return k, o['arg']
    if k == 'cond':
        return None, 0
    base = k.split('_')[0]                                   # two_register: add_const, sub_other, mul_const ...
    return base, (o.get('arg', 0) if k.endswith('_const') else 0)


def prior(p, lms):
    feats = []
    for s in lms:
        k = s['step']
        ko, ao = encode(p['steps'][k - 1])
        kb, ab = encode(p['steps'][k - 2]) if k > 1 else (None, None)
        ka, aa = encode(p['steps'][k]) if k < len(p['steps']) else (None, None)
        has_b, has_a = k > 1, k < len(p['steps'])
        f = [float(ko == a) for a in ('add', 'sub', 'mul')] + [ao / 15, k / 5,
             float(has_b and kb == ko), float(has_b and ab == ao), float(has_a and ka == ko), float(has_a and aa == ao)]
        feats.append(f + [0.] * (17 - len(f)))
    return np.array(feats, np.float32).reshape(-1, 17)


def check_prior_on_chain():
    """The adapted encoder must equal the frozen ac.prior on every chain problem."""
    n = 0
    for run in (A_RUN, B_RUN):
        _, items = bd.load_items(run)
        for it in items:
            p = it['problem']
            if p['family'] != 'chain':
                continue
            lms = [dict(step=k) for k in range(1, len(p['steps']) + 1)]
            if not np.array_equal(prior(p, lms), ac.prior(p, lms)):
                raise SystemExit(f'Adapted prior differs from frozen prior on chain {p["group_id"]}')
            n += 1
    return n


# ------------------------------------------------------------------ bookkeeping
def manifest():
    m = cac.manifest()
    for n in (PROTOCOL, 'followup_studies.py'):
        m[n] = bd.file_sha(bd.HERE / n)
    return m


def verify():
    if json.loads((OUT / 'manifest.json').read_text()) != manifest():
        raise SystemExit('Source, protocol or frozen weights changed since follow-up freeze.')


def freeze():
    if (OUT / 'manifest.json').exists():
        log('already frozen'); verify(); return
    if not (cac.OUT / 'test_report.json').exists():
        raise SystemExit('Collection A chain confirmation must be complete first.')
    cac.verify()
    n = check_prior_on_chain()
    OUT.mkdir(parents=True, exist_ok=True)
    m = manifest()
    fr.save(OUT / 'manifest.json', m)
    f = json.loads((A_RUN / 'FROZEN.json').read_text())
    fr.save(OUT / 'FROZEN_before_followup.json', f)
    if 'heldout_test' not in f['unsealed_roles']:
        f['unsealed_roles'] = f['unsealed_roles'] + ['heldout_test']
    f['followup_protocol_sha256'] = bd.file_sha(bd.HERE / PROTOCOL)
    f['followup_manifest_sha256'] = bd.sha(m)
    fr.save(A_RUN / 'FROZEN.json', f)
    fr.save(OUT / 'adoption.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), protocol_sha256=bd.file_sha(bd.HERE / PROTOCOL),
                                        manifest_sha256=bd.sha(m), chain_prior_identity_checked=n))
    log(f'frozen; adapted prior identical to frozen prior on {n} chain problems; heldout_test unsealed')


def records(name, purpose):
    r, role, fam = SETS[name]
    return [q for q in bd.load_outputs(run_of(r), role, purpose=purpose)
            if q['problem']['family'] == fam and q['arm']['arm'] in ('clean', 'irrelevant')]


# ------------------------------------------------------------------ captures
import argparse as _argparse


class _RoleParser(_argparse.ArgumentParser):
    """Same parser, but --role also accepts heldout_test. Extraction code is untouched."""
    def add_argument(self, *a, **k):
        if '--role' in a:
            k['choices'] = ('calibration', 'test', 'heldout_test')
        return super().add_argument(*a, **k)


def amend():
    """Record a technical-only change to this script after freeze, before any evaluation."""
    if (OUT / 'report.json').exists():
        raise SystemExit('Evaluation already ran; amendments are not allowed.')
    old = json.loads((OUT / 'manifest.json').read_text())
    new = manifest()
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if changed != ['followup_studies.py']:
        raise SystemExit(f'Only followup_studies.py may change in an amendment; changed: {changed}')
    n = len(list(OUT.glob('amendment_*.json'))) + 1
    fr.save(OUT / f'amendment_{n}.json', dict(
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), old_sha256=old['followup_studies.py'],
        new_sha256=new['followup_studies.py'],
        reason='Frozen attention_confirmation_capture.py restricts --role to calibration/test, so heldout_test capture '
               'stopped. The amended script widens only the accepted role list via a parser subclass; extraction, '
               'protocol, thresholds and scoring are unchanged. No follow-up outcome had been computed.'))
    fr.save(OUT / 'manifest.json', new)
    log(f'amendment {n} recorded')


def capture_routing():
    verify()
    import attention_confirmation_capture as acc
    for role, fam in (('calibration', 'conditional'), ('test', 'conditional'), ('heldout_test', 'two_register')):
        shim = types.SimpleNamespace(**{k: getattr(bd, k) for k in dir(bd) if not k.startswith('__')})
        shim.load_outputs = (lambda fam_: lambda run, r, purpose='analysis', with_hidden=False: [
            q for q in bd.load_outputs(run, r, purpose='followup_routing_capture_' + r, with_hidden=with_hidden)
            if q['problem']['family'] == fam_ and q['arm']['arm'] in ('clean', 'irrelevant')])(fam)
        acc.bd, acc.RUN = shim, A_RUN
        acc.argparse = types.SimpleNamespace(ArgumentParser=_RoleParser)   # frozen parser only lists calibration/test
        sys.argv = ['attention_confirmation_capture.py', '--role', role, '--limit', '100000']
        log('routing capture', role, fam)
        acc.main()


def lookback_features(model, q, ids, plen, lms):
    with torch.no_grad():
        att = model.model(input_ids=torch.tensor(ids[None, :], dtype=torch.long), use_cache=False, output_attentions=True).attentions
    out = []
    for s in lms:
        lab = next(x for x in q['label']['steps'] if x['step'] == s['step'])
        line_start = q['text'].rfind('\n', 0, lab['span'][0]) + 1
        ix = next(i for i, (a, b) in enumerate(q['token_spans']) if b > line_start)
        qs, qe = plen + ix - 1, plen + s['index'] - 1
        assert qs <= qe < len(ids)
        feat = []
        for layer in range(len(att)):
            a = att[layer][0, :, qs:qe + 1, :].float().numpy()          # heads, queries, keys
            ratios = []
            for j, qi in enumerate(range(qs, qe + 1)):
                row = a[:, j, :qi + 1]
                ctx = row[:, :plen].mean(1)
                new = row[:, plen:qi + 1].mean(1) if qi >= plen else np.zeros_like(ctx)
                ratios.append(ctx / np.maximum(ctx + new, 1e-12))
            feat.append(np.mean(ratios, 0))
        out.append(np.concatenate(feat))
    return np.array(out, np.float32).reshape(len(lms), -1)


def capture_lookback():
    verify()
    from transformers import AutoModelForCausalLM
    os.environ['HF_HUB_OFFLINE'] = '1'
    torch.set_num_threads(2)
    design, _ = bd.load_items(A_RUN)
    model = AutoModelForCausalLM.from_pretrained(design['model'], local_files_only=True, dtype=torch.float32,
                                                 attn_implementation='eager').eval()
    for name in ('b_dev', 'chain_cal', 'chain_test', 'cond_cal', 'cond_test', 'reg_test'):
        r_, role, _ = SETS[name]
        run = run_of(r_)
        recs = records(name, 'followup_lookback_capture_' + name)
        start, done = time.monotonic(), 0
        for q in recs:
            path = run / 'lookback_capture' / (q['key'] + '.npz')
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            _, p = bd.out_paths(run, dict(role=role, problem=q['problem'], arm=q['arm']))
            with np.load(p) as z:
                ids, plen = z['all_ids'], int(z['prompt_len'])
            lms = pp.landmarks(q)
            feats = lookback_features(model, q, ids, plen, lms) if lms else np.zeros((0, 336), np.float32)
            assert feats.shape == (len(lms), 336), feats.shape
            np.savez_compressed(path, lookback=feats, indices=np.array([s['index'] for s in lms]))
            done += 1
            if done % 50 == 0:
                log(f'lookback {name}: {done} new, {(time.monotonic() - start) / done:.2f}s each')
        log(f'lookback {name}: complete ({len(recs)} trajectories)')


# ------------------------------------------------------------------ Lookback heads
_orig_matrix = ar.matrix


def _matrix(r, mode):
    if mode == 'lookback':
        return np.concatenate([r['attention_lookback'], r['prior']], 1)
    return _orig_matrix(r, mode)


ar.matrix = _matrix


def fit_lookback():
    verify()
    torch.set_num_threads(2)
    hd = OUT / 'lookback_heads'
    hd.mkdir(parents=True, exist_ok=True)
    logs = []
    for seed in SEEDS:
        if all((hd / f's{seed}_f{f}.pt').exists() for f in FOLDS):
            continue
        rows = pp.load(seed)
        ip.enrich(rows)
        for r in rows:
            if not fr.is_primary(r):
                continue
            with np.load(B_RUN / 'lookback_capture' / (r['key'] + '.npz')) as z:
                assert z['indices'].tolist() == [s['index'] for s in r['landmarks']] if len(r['landmarks']) else True
                r['attention_lookback'] = z['lookback'].astype(np.float32)
        for fold, (fit, cv, test, _) in enumerate(fr.partitions(rows, seed)):
            model = ar.train(fit, fold, 'lookback', seed * 100 + fold)
            torch.save(dict(state=model.state_dict(), mean=torch.from_numpy(model.mu), scale=torch.from_numpy(model.sd), mode='lookback'),
                       hd / f's{seed}_f{fold}.pt')
            logs.append(dict(seed=seed, fold=fold, **model.training_log))
            log(f'lookback head seed {seed} fold {fold} fitted')
    if logs:
        fr.save(OUT / 'lookback_training.json', logs)
    fr.save(OUT / 'lookback_heads_sha256.json', {p.name: bd.file_sha(p) for p in sorted(hd.glob('*.pt'))})


def lookback_heads():
    hs = []
    for seed in SEEDS:
        for fold in FOLDS:
            saved = torch.load(OUT / 'lookback_heads' / f's{seed}_f{fold}.pt', weights_only=True)
            h = ar.Head(saved['mean'].numpy(), saved['scale'].numpy(), 'lookback')
            h.load_state_dict(saved['state'])
            hs.append(h.eval())
    return hs


# ------------------------------------------------------------------ scoring
def compute(name, ensemble, lheads, purpose):
    r_, role, fam = SETS[name]
    run = run_of(r_)
    recs = records(name, purpose)
    sizes = collections.Counter(q['arm']['group_id'] for q in recs)
    rows, risks = [], {m: [] for m in ALL}
    for q in recs:
        _, p = bd.out_paths(run, dict(role=role, problem=q['problem'], arm=q['arm']))
        with np.load(p) as z:
            h = z['states'].astype(np.float32)
        n = len(h)
        v = h / np.maximum(np.linalg.norm(h, axis=2, keepdims=True), 1e-8)
        lm = pp.landmarks(q)
        x = np.concatenate([v.reshape(n, -1), (v - v[0]).reshape(n, -1)], 1)[[s['index'] for s in lm]]
        r = dict(key=q['key'], group=q['arm']['group_id'], family=fam, arm=q['arm']['arm'], n=n,
                 end=max(i for i, (a, b) in enumerate(q['token_spans']) if b > a), complete=q['label']['complete'],
                 wrong=not (q['label']['complete'] and q['label']['final_state_correct']),
                 onset=(q['token_states']['global'] or {}).get('onset_token'), weight=1. / sizes[q['arm']['group_id']],
                 x=x, landmarks=lm, prior=prior(q['problem'], lm))
        for sub, keys in (('attention_confirmation_capture', ('generic', 'routing')), ('lookback_capture', ('lookback',))):
            with np.load(run / sub / (q['key'] + '.npz')) as z:
                if len(lm):
                    assert z['indices'].tolist() == [s['index'] for s in lm]
                for k in keys:
                    r['attention_' + k] = z[k].astype(np.float32)
        pool = torch.from_numpy(rolling(h.reshape(n, -1), 8))
        acc = {m: np.zeros(n, np.float64) for m in ALL}
        for (b, heads), lh in zip(ensemble, lheads):
            with torch.no_grad():
                raw = b.mlp(pool)
                base = (raw[:, 1] - raw[:, 0]).numpy()
            for mode in ALL:
                delta = np.zeros(n, np.float32)
                head = lh if mode == 'lookback' else heads.get(mode)
                if mode != 'baseline' and len(lm):
                    for s, value in zip(lm, head.values(r)):
                        delta[s['index']:] = value
                acc[mode] += torch.sigmoid(torch.from_numpy(base + delta)).numpy()
        for mode in ALL:
            risks[mode].append(acc[mode] / len(ensemble))
        rows.append({k: r[k] for k in ('key', 'group', 'family', 'arm', 'n', 'end', 'complete', 'wrong', 'onset', 'weight')})
    return rows, risks


def summarize(rows, risks, rules, methods=ALL):
    res = {m: [fr.output(r, rk, rules[m], 0) for r, rk in zip(rows, risks[m])] for m in methods}
    out = dict(population=dict(trajectories=len(rows), problems=len({r['group'] for r in rows}),
                               wrong_trajectories=sum(r['wrong'] for r in rows),
                               problems_with_wrong=len({r['group'] for r in rows if r['wrong']}),
                               fully_correct_problems=len({r['group'] for r in rows} - {r['group'] for r in rows if r['wrong']}),
                               correct_fraction=1 - sum(r['wrong'] for r in rows) / max(len(rows), 1)),
               methods={}, thresholds={m: rules[m]['threshold'] for m in methods})
    for m in methods:
        s = fr.summary(res[m])
        y = [o['wrong'] for o in res[m]]
        if 0 < sum(y) < len(y):
            s['pauc10'] = float(roc_auc_score(y, [o['score'] for o in res[m]], sample_weight=[o['weight'] for o in res[m]], max_fpr=.1))
        out['methods'][m] = s
    comps = {}
    if out['population']['problems_with_wrong']:
        for a, b in (('routing', 'baseline'), ('routing', 'generic'), ('routing', 'lookback'), ('lookback', 'baseline'),
                     ('routing', 'instruction_only')):
            if a in res and b in res:
                comps[f'{a}-{b}'] = dict(diff=out['methods'][a]['detection'] - out['methods'][b]['detection'],
                                         ci95=fr.paired_ci(res[a], res[b]))
    out['comparisons'] = comps
    return out, res


def evaluate():
    verify()
    if (OUT / 'report.json').exists():
        raise SystemExit('Follow-up evaluation already run once; read followup/report.json.')
    torch.set_num_threads(2)
    ensemble, lheads = ac.models(), lookback_heads()
    chain_rules = json.loads((cac.OUT / 'thresholds.json').read_text())
    frozen_primary = {m: chain_rules[m]['primary'] for m in METHODS}
    # 0. generalized scorer must reproduce the saved chain confirmation exactly
    rows, risks = compute('chain_test', ensemble, lheads, 'followup_reproduce_chain_test')
    saved = json.loads((cac.OUT / 'test_outcomes.json').read_text())['primary']
    bad = 0
    for m in METHODS:
        ref = {o['key']: o for o in saved[m]}
        for r, rk in zip(rows, risks[m]):
            o = fr.output(r, rk, frozen_primary[m], 0)
            bad += o['trigger'] != ref[r['key']]['trigger'] or abs(o['score'] - ref[r['key']]['score']) > 1e-6
    if bad:
        raise SystemExit(f'Generalized scorer does not reproduce the chain confirmation ({bad} mismatches); stopping.')
    log('reproduction of chain confirmation: exact')
    chain_test = (rows, risks)
    # 1. Lookback threshold on chain calibration (matched 5% rule)
    crows, crisks = compute('chain_cal', ensemble, lheads, 'followup_lookback_calibration')
    look_rule = cac.matched_threshold(crows, crisks['lookback'])
    rules_chain = dict(frozen_primary, lookback=look_rule)
    fr.save(OUT / 'lookback_threshold.json', look_rule)
    report = dict(protocol_sha256=bd.file_sha(bd.HERE / PROTOCOL), reproduction_mismatches=0,
                  lookback_calibration=look_rule)
    # L1
    report['L1_chain_test'], _ = summarize(*chain_test, rules_chain)
    # T1 primary (chain thresholds, no recalibration)
    t_rows, t_risks = compute('cond_test', ensemble, lheads, 'followup_transfer_conditional_test')
    report['T1_conditional_chain_thresholds'], _ = summarize(t_rows, t_risks, rules_chain)
    # T1b recalibrated on conditional calibration
    k_rows, k_risks = compute('cond_cal', ensemble, lheads, 'followup_transfer_conditional_calibration')
    cond_rules = {m: cac.matched_threshold(k_rows, k_risks[m]) for m in ALL}
    report['T1b_conditional_recalibrated'], _ = summarize(t_rows, t_risks, cond_rules)
    report['T1b_conditional_recalibrated']['calibration'] = {m: cond_rules[m] for m in ALL}
    # T2 heldout two_register
    g_rows, g_risks = compute('reg_test', ensemble, lheads, 'followup_transfer_two_register')
    report['T2_two_register_chain_thresholds'], _ = summarize(g_rows, g_risks, rules_chain)
    pop = report['T2_two_register_chain_thresholds']['population']
    report['T2_descriptive_only'] = pop['problems_with_wrong'] < 20 or pop['fully_correct_problems'] < 20
    # decisions
    t1 = report['T1_conditional_chain_thresholds']
    c = t1['comparisons'].get('routing-baseline')
    report['T1_transfer_confirmed'] = bool(c and c['diff'] > 0 and c['ci95'][0] > 0 and t1['methods']['routing']['pooled_problem_fpr'] <= .10)
    l1 = report['L1_chain_test']['comparisons']['routing-lookback']
    report['L1_routing_better_than_lookback'] = bool(l1['ci95'][0] > 0)
    report['L1_lookback_better_than_routing'] = bool(l1['ci95'][1] < 0)
    fr.save(OUT / 'report.json', report)
    brief = {}
    for key in ('L1_chain_test', 'T1_conditional_chain_thresholds', 'T1b_conditional_recalibrated', 'T2_two_register_chain_thresholds'):
        sec = report[key]
        brief[key] = dict(population=sec['population'],
                          detection={m: round(sec['methods'][m]['detection'], 3) if sec['methods'][m].get('detection') is not None else None for m in ALL},
                          fpr={m: round(sec['methods'][m]['pooled_problem_fpr'], 3) if sec['methods'][m].get('pooled_problem_fpr') is not None else None for m in ALL},
                          comparisons={k: [round(v['diff'], 3)] + [round(x, 3) for x in v['ci95']] for k, v in sec['comparisons'].items()})
    brief.update({k: report[k] for k in ('T1_transfer_confirmed', 'L1_routing_better_than_lookback', 'L1_lookback_better_than_routing', 'T2_descriptive_only')})
    print(json.dumps(brief, indent=1))


def run_all():
    for step in (freeze, capture_routing, capture_lookback, fit_lookback, evaluate):
        log('=== step', step.__name__)
        step()


if __name__ == '__main__':
    steps = dict(freeze=freeze, capture_routing=capture_routing, capture_lookback=capture_lookback,
                 fit_lookback=fit_lookback, evaluate=evaluate, run_all=run_all, amend=amend)
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
