"""Mid-line routing: development check (Temporal-B development data only; no sealed data).

Weak spot being fixed: the frozen routing detector reads attention only at the end of each step line, so the final
step never gets a reading before the answer completes (routing missed ~85% of final-step errors on Collection A).

Candidate ("routing_both"): add a second reading per step at the operator token (the moment the model writes
+, - or *, before the number and result). Same attention features (instruction / neighbour / previous-line routing,
layers 5/11/17, fp32 replay), same residual head, same training function, same folds and seeds as routing.
Comparator ("routing_end"): identical pipeline with end-of-line readings only (= the frozen design, retrained here
with the same supervision so the two differ only in the extra reading).

Supervision (both methods): a step is labelled positive from the START of the first erroneous step line (labels
otherwise mark the error from the result digits, which would call the operator moment 'safe'). This does not change
end-of-line labels. Evaluation uses the original onset.

Pre-declared development gate (fixed before running; see GATE): proceed to a fresh confirmation only if
  - mean detection gain (routing_both - routing_end) over seeds 7/42/137 >= 3 points,
  - mean gain on errors whose first wrong step is the final step >= 15 points, and
  - routing_both pooled problem FPR <= 10% in every seed.
Otherwise the idea is recorded as failed in development. Development data were used many times before; passing
this gate is not evidence of improvement, only permission to spend fresh data.

    python midline_routing_dev.py capture     # ~15 min: operator-token attention for 480 dev trajectories
    python midline_routing_dev.py evaluate    # ~15 min: train/evaluate both methods, 3 seeds x 5 folds
"""
import collections
import copy
import json
import os
import re
import sys
import time

import numpy as np
import torch

import attention_provenance_robustness as ar
import bench_data as bd
import final_development_run as fr
import final_revision_calibration as cal
import instruction_innovation_pilot as ip
import multistep_bench as mb
import paired_propagation_pilot as pp
import temporal_experiment as t
from temporal_experiment_data import RUN as B_RUN

CAP_END = B_RUN / 'attention_provenance_fp32'          # existing end-of-line routing features for dev
OUT = B_RUN / 'midline_routing_dev'
SEEDS = (7, 42, 137)
GATE = dict(mean_gain_min=0.03, final_step_gain_min=0.15, max_fpr=0.10)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def mid_landmarks(q):
    """Operator-token reading for each scorable step line: index = token containing the operator symbol."""
    spans, text, out = q['token_spans'], q['text'], []
    for s in q['label']['steps']:
        if s['cls'] not in t.CLASSES or s.get('span') is None:
            continue
        ls = text.rfind('\n', 0, s['span'][0]) + 1
        le = text.find('\n', s['span'][1])
        m = mb.EQ_ONE.match(text[ls:le if le >= 0 else len(text)])
        if not m:
            continue
        op_char = ls + m.start(3)
        idx = next((i for i, (a, b) in enumerate(spans) if b > op_char), None)
        if idx is not None and idx >= 1:
            out.append(dict(step=s['step'], index=idx, kind='mid'))
    return out


def line_start_token(q, step_no):
    s = next(x for x in q['label']['steps'] if x['step'] == step_no)
    ls = q['text'].rfind('\n', 0, s['span'][0]) + 1
    return next(i for i, (a, b) in enumerate(q['token_spans']) if b > ls)


def routing_features(result, prompt, plen, ids, r, lms, spans):
    """Identical feature computation to attention_confirmation_capture.py, for arbitrary landmark indices."""
    opmasks = {int(m[1]): np.array([a < m.end() and b > m.start() for a, b in spans])
               for m in re.finditer(r'Operation (\d+):[^\n]+', prompt)}
    assert len(opmasks) == len(r['problem']['steps'])
    allop = np.any(np.stack(list(opmasks.values())), axis=0)
    routing, generic = [], []
    for s in lms:
        k = s['step']
        lab = next(x for x in r['label']['steps'] if x['step'] == k)
        line_start = r['text'].rfind('\n', 0, lab['span'][0]) + 1
        ix = next(i for i, (a, b) in enumerate(r['token_spans']) if b > line_start)
        qs, qe = plen + ix - 1, plen + s['index'] - 1
        assert qs <= qe < len(ids)
        prev = next((x for x in r['label']['steps'] if x['step'] == k - 1), None)
        if prev is None:
            j = prompt.rfind('Step 1:'); assert j >= 0; a0, b0 = j, len(prompt)
        else:
            a0 = len(prompt) + r['text'].rfind('\n', 0, prev['span'][0]) + 1; b0 = len(prompt) + prev['span'][1]
        pm = np.array([aa < b0 and bb > a0 for aa, bb in spans])
        neighbors = np.zeros(len(ids), bool)
        for kk in (k - 1, k + 1):
            if kk in opmasks:
                neighbors |= opmasks[kk]
        mask = (opmasks[k], neighbors, pm, allop)
        rr, gg = [], []
        for layer in (5, 11, 17):
            pr, pg = [], []
            for qi in (qs, qe):
                a = result.attentions[layer][0, :, qi, :qi + 1].float().numpy()
                current, neighbor, prv, allo = [m_[:qi + 1] for m_ in mask]
                opmass = a[:, allo].sum(1)
                cur = a[:, current].sum(1) / (opmass + 1e-8); near = a[:, neighbor].sum(1) / (opmass + 1e-8); carry = a[:, prv].sum(1)
                pr.append(np.stack([cur, near, carry, carry * (1 - cur)], 1))
                context = a[:, :plen].sum(1); gen = a[:, plen:].sum(1)
                ent = -(a * np.log(a + 1e-8)).sum(1) / np.log(max(qi + 1, 2)); peak = a.max(1)
                pg.append(np.stack([context, gen, ent, peak], 1))
            rr.append(np.concatenate([pr[1], pr[1] - pr[0]], 1).ravel())
            gg.append(np.concatenate([pg[1], pg[1] - pg[0]], 1).ravel())
        routing.append(np.concatenate(rr)); generic.append(np.concatenate(gg))
    return np.array(routing, np.float32).reshape(-1, 336), np.array(generic, np.float32).reshape(-1, 336)


def capture():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ['HF_HUB_OFFLINE'] = '1'
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    fr.save(OUT / 'adoption.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), gate=GATE,
                                        source_sha256=bd.file_sha(bd.HERE / 'midline_routing_dev.py'), development_only=True))
    design, _ = bd.load_items(B_RUN)
    tok = AutoTokenizer.from_pretrained(design['model'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(design['model'], local_files_only=True, dtype=torch.float32,
                                                 attn_implementation='eager').eval()
    recs = [q for q in bd.load_outputs(B_RUN, 'dev', purpose='midline_routing_dev_capture') if fr.is_primary(
        dict(family=q['problem']['family'], arm=q['arm']['arm']))]
    done = 0
    for r in recs:
        path = OUT / 'capture_mid' / (r['key'] + '.npz')
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        _, p = bd.out_paths(B_RUN, dict(role='dev', problem=r['problem'], arm=r['arm']))
        with np.load(p) as z:
            ids, plen = z['all_ids'], int(z['prompt_len'])
        lms = mid_landmarks(r)
        if not lms:
            np.savez_compressed(path, routing=np.zeros((0, 336), np.float32), generic=np.zeros((0, 336), np.float32), indices=np.zeros(0, int))
            continue
        prompt = tok.decode(ids[:plen].tolist(), skip_special_tokens=False)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        assert enc['input_ids'] == ids[:plen].tolist(), 'Prompt token round-trip failed'
        spans = enc['offset_mapping'] + [[a + len(prompt), b + len(prompt)] for a, b in r['token_spans']]
        with torch.no_grad():
            result = model.model(input_ids=torch.tensor(ids[None, :], dtype=torch.long), use_cache=False, output_attentions=True)
        routing, generic = routing_features(result, prompt, plen, ids, r, lms, spans)
        np.savez_compressed(path, routing=routing, generic=generic, indices=np.array([s['index'] for s in lms]),
                            steps=np.array([s['step'] for s in lms]))
        done += 1
        if done % 50 == 0:
            log(f'{done} captured')
    log(f'capture complete ({len(recs)} trajectories)')


def build_rows(seed, recs):
    rows = pp.load(seed)
    ip.enrich(rows)
    end_rows, both_rows = [], []
    for r in rows:
        if not fr.is_primary(r):
            continue
        q = recs[r['key']]
        with np.load(CAP_END / (r['key'] + '.npz')) as z:
            if len(r['landmarks']):
                assert z['indices'].tolist() == [s['index'] for s in r['landmarks']]
            end_att = z['routing'].astype(np.float32)
        mid = mid_landmarks(q)
        with np.load(OUT / 'capture_mid' / (r['key'] + '.npz')) as z:
            mid_att = z['routing'].astype(np.float32)
            assert z['indices'].tolist() == [s['index'] for s in mid]
        go = (q['token_states']['global'] or {}).get('onset_step')
        train_onset = line_start_token(q, go) if (r['wrong'] and go is not None) else r['onset']
        meta = dict(onset_step=go, n_steps=len(q['problem']['steps']), eval_onset=r['onset'], train_onset=train_onset)
        # end-only rows (comparator)
        e = dict(r, attention_routing=end_att, **meta)
        e['x'] = np.zeros((len(r['landmarks']), 1), np.float32)
        e['prior'] = ip_prior(q['problem'], r['landmarks'])
        # end + mid rows, landmarks sorted by token index so later readings take over from their position
        tagged = [(s, end_att[i]) for i, s in enumerate(r['landmarks'])] + [(s, mid_att[i]) for i, s in enumerate(mid)]
        tagged.sort(key=lambda x: x[0]['index'])
        both = [s for s, _ in tagged]
        b = dict(r, landmarks=both, **meta)
        b['attention_routing'] = np.array([f for _, f in tagged], np.float32).reshape(-1, 336)
        b['x'] = np.zeros((len(both), 1), np.float32)
        b['prior'] = ip_prior(q['problem'], both)
        end_rows.append(e); both_rows.append(b)
    return end_rows, both_rows


def ip_prior(p, lms):
    import attention_confirmation as ac
    return ac.prior(p, lms) if lms else np.zeros((0, 17), np.float32)


def with_train_onset(rows):
    out = []
    for r in rows:
        c = dict(r); c['onset'] = r['train_onset']; out.append(c)
    return out


def final_step_detection(outs, rows):
    meta = {r['key']: r for r in rows}
    num = den = 0.
    for o in outs:
        m = meta[o['key']]
        if o['wrong'] and m['onset_step'] is not None and m['onset_step'] == m['n_steps']:
            num += o['weight'] * o['early']; den += o['weight']
    return (num / den if den else None), den


def evaluate():
    if (OUT / 'report.json').exists():
        raise SystemExit('Development evaluation already recorded; read report.json.')
    adoption = json.loads((OUT / 'adoption.json').read_text())
    if adoption['source_sha256'] != bd.file_sha(bd.HERE / 'midline_routing_dev.py'):
        raise SystemExit('Script changed after capture/adoption; record a new study instead of editing this one.')
    torch.set_num_threads(2)
    recs = {q['key']: q for q in bd.load_outputs(B_RUN, 'dev', purpose='midline_routing_dev_evaluate')}
    report = dict(gate=GATE, seeds={})
    for seed in SEEDS:
        end_rows, both_rows = build_rows(seed, recs)
        res = {'routing_end': [], 'routing_both': []}
        for name, rows in (('routing_end', end_rows), ('routing_both', both_rows)):
            for fold, (fit, cv, test, _) in enumerate(fr.partitions(rows, seed)):
                model = ar.train(with_train_onset(fit), fold, 'routing', seed * 100 + fold)
                rule = cal.choose_threshold(cv, [ip.risk(model, r, fold) for r in cv], target=.08)
                test = [r for r in test if fr.is_primary(r)]
                res[name].extend(fr.output(dict(r, onset=r['eval_onset']), ip.risk(model, r, fold), rule, seed) for r in test)
            log(f'seed {seed} {name} done')
        s = {m: fr.summary(v) for m, v in res.items()}
        fs = {m: final_step_detection(v, end_rows) for m, v in res.items()}
        report['seeds'][seed] = dict(
            detection={m: s[m]['detection'] for m in res}, pooled_fpr={m: s[m]['pooled_problem_fpr'] for m in res},
            false_alarms={m: f"{s[m]['false_alarm_groups']}/{s[m]['negative_groups']}" for m in res},
            final_step_detection={m: fs[m][0] for m in res}, final_step_weight=fs['routing_end'][1],
            both_minus_end_ci95=fr.paired_ci(res['routing_both'], res['routing_end']))
        fr.save(OUT / f'outcomes_s{seed}.json', res)
    seeds = report['seeds'].values()
    gain = float(np.mean([v['detection']['routing_both'] - v['detection']['routing_end'] for v in seeds]))
    fgain = float(np.mean([(v['final_step_detection']['routing_both'] or 0) - (v['final_step_detection']['routing_end'] or 0) for v in seeds]))
    max_fpr = max(v['pooled_fpr']['routing_both'] for v in seeds)
    report.update(mean_gain=gain, mean_final_step_gain=fgain, max_fpr_routing_both=max_fpr,
                  gate_passed=bool(gain >= GATE['mean_gain_min'] and fgain >= GATE['final_step_gain_min'] and max_fpr <= GATE['max_fpr']))
    fr.save(OUT / 'report.json', report)
    print(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else ''
    {'capture': capture, 'evaluate': evaluate}.get(step, lambda: print(__doc__))()
