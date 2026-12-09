"""Dev pilot v3: explicit comparisons, distinct and counterbalanced branches, misread-input corruption.

v1 and v2 stay frozen and untouched (their design hashes and labels reproduce exactly).

Why: v2 equation_example/L2 passed the numeric gate, but its errors were almost all conditional-step
operation/branch failures (conditional steps 33% locally correct vs ~85-95% for add/sub/mul). The branch
audit showed accuracy collapsing when the condition was FALSE (v<T: 10-23%), several distinct malformed
patterns in which the model spontaneously wrote a comparison, and 35 conditionals whose two branches were
identical. Hypothesis, not established: the comparison is an implicit decision the model makes badly,
as the arithmetic was in v1. v3 makes it explicit and removes the generator flaw.

Changes (all frozen in design.json):
  format       equation_cmp: "Step k: 14 > 18 is false, so 14 * 2 = 28"; and equation_cmp_example, whose
               worked example has one TRUE and one FALSE comparison and both phrasings
  generator    distinct_branches; cond_phrasing='balanced' ("greater than T" / "at most T")
  arms         clean for every item; decision_critical (misread start value, arithmetically consistent
               Step 1) for the first --n-corrupt problems per family per cell, paired with the same clean item
  generation   stops after the last requested step line (stopping rule recorded per output)
  seeds        new pilot block, disjoint from v1, v2 and every benchmark role

Gate for selecting a (format, level) cell, all on the clean arm unless stated:
  local step accuracy in [0.65, 0.80]; incomplete problems <= 5%; >= 15 problems with a new error;
  complete collection; BALANCE: local accuracy of conditional steps and of arithmetic steps each in
  [0.40, 0.95], and >= 10 new-error problems in EACH family; CORRUPTED ARM: >= 90% of corrupted items
  scorable at step 2 and >= 50% of those faithfully propagate (propagated_error) at step 2.
Selection: closest pooled local accuracy to 0.725 among passing cells; ties -> fewer steps -> no example.

    python dev_pilot_v3.py prepare
    python dev_pilot_v3.py run --max-minutes 60
    python dev_pilot_v3.py report
"""
import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import dev_pilot as v1
import multistep_bench as mb

HERE = Path(__file__).resolve().parent
FORMATS = ('equation_cmp', 'equation_cmp_example')
FLAGS = dict(distinct_branches=True, cond_phrasing='balanced', corruption='misread_input')
LEVELS = [dict(lv, **FLAGS) for lv in v1.LEVELS[:3]]
SEED_BLOCK = 800_000            # v1 < 400_000; v2 in [600_000, 720_100)
GATE = dict(v1.GATE, stratum_acc_low=.40, stratum_acc_high=.95, min_new_error_problems_per_family=10,
            min_corrupted_scorable=.90, min_faithful_propagation=.50)
LIMITS = v1.LIMITS
CMP_NOTE = ('Conditional lines state the comparison and its truth value. Classes still come from the written '
            'result only; comparison diagnoses (comparison_claim, branch_mapping, ...) are descriptive.')


def cap_for(n_steps):
    return 28 * n_steps + 24    # comparison lines are longer; generation also stops after the last step


def pilot_items(n, n_corrupt):
    items = []
    for fi, fmt in enumerate(FORMATS):
        for li, level in enumerate(LEVELS):
            cfg = v1.level_cfg(level)
            for fam in v1.FAMILIES:
                for i in range(n):
                    seed = cfg['seed'] + mb.ROLE_OFFSETS['pilot'] + SEED_BLOCK + fi * 50_000 + li * 10_000 + i
                    p = mb.make_problem(fam, seed, cfg, 'pilot')
                    arms = {a['arm']: a for a in mb.make_arms(p, cfg, fmt)}
                    for arm in (['clean', 'decision_critical'] if i < n_corrupt else ['clean']):
                        items.append(dict(format=fmt, level=level['name'], problem=p, arm=arms[arm]))
    return items


def run_dir(decoding, n, n_corrupt):
    return HERE / 'dev_pilot_runs' / f'v3_{decoding}_n{n}_c{n_corrupt}'


def prepare(decoding, n, n_corrupt):
    w, items = run_dir(decoding, n, n_corrupt), pilot_items(n, n_corrupt)
    design = dict(version=3, model=v1.MODEL, decoding=decoding, decoding_settings=v1.DECODING[decoding],
                  formats=list(FORMATS), levels=LEVELS, gate=GATE, families=list(v1.FAMILIES), n_per_family=n,
                  n_corrupt_per_family=n_corrupt, arms=['clean', 'decision_critical'], role='pilot',
                  seed_offset=mb.ROLE_OFFSETS['pilot'] + SEED_BLOCK, items_hash=mb.digest(items),
                  label_contract=mb.LABEL_CONTRACT, cmp_note=CMP_NOTE, benchmark_schema=mb.SCHEMA,
                  caps={lv['name']: cap_for(lv['n_steps']) for lv in LEVELS},
                  stopping='Stop once a complete line for the last requested step, or any later step line, appears.',
                  selection='Closest pooled clean local accuracy to gate.target among passing cells; '
                            'ties -> fewer steps -> no example.',
                  exclusions='No calibration/test/heldout outcomes. No hidden states saved.')
    w.mkdir(parents=True, exist_ok=True)
    path = w / 'design.json'
    if path.exists() and json.loads(path.read_text()) != design:
        raise SystemExit('Frozen v3 design differs; use a new run directory. Frozen designs are never edited.')
    v1.atomic(path, design)
    return w, design, items


def out_path(w, it):
    return w / 'outputs' / it['format'] / it['level'] / it['arm']['arm'] / f"{it['problem']['group_id']}.json"


def save_output(w, design, it, text, n_tokens, cap, stopped_by, source):
    rec = dict(format=it['format'], level=it['level'], arm=it['arm']['arm'], group_id=it['problem']['group_id'],
               family=it['problem']['family'], design_hash=mb.digest(design), item_hash=mb.digest(it), text=text,
               n_tokens=n_tokens, cap=cap, hit_cap=n_tokens >= cap, stopped_by=stopped_by, generation_source=source,
               label=mb.label(it['problem'], it['arm'], text))
    p = out_path(w, it)
    p.parent.mkdir(parents=True, exist_ok=True)
    v1.atomic(p, rec)


def finished(text, n_steps):
    """True once the last requested step has a complete line, or a later step line has started."""
    if re.search(rf'(?m)^[ \t]*Step[ \t]+{n_steps}[ \t]*:.*\n', text):
        return True
    return any(int(k) > n_steps for k in re.findall(r'(?m)^[ \t]*Step[ \t]+(\d+)[ \t]*:', text))


def worker(decoding, n, n_corrupt, max_minutes):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    w, design, items = prepare(decoding, n, n_corrupt)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(v1.MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(v1.MODEL, local_files_only=True, dtype='auto').eval()
    gc = model.generation_config.__class__.from_dict(model.generation_config.to_dict())
    for k, v in v1.DECODING[decoding].items():
        setattr(gc, k, v)
    runtime = dict(design_hash=mb.digest(design), revision=getattr(model.config, '_commit_hash', None),
                   torch=torch.__version__, transformers=transformers.__version__, device='cpu', dtype=str(model.dtype),
                   effective_generation_config={k: v for k, v in gc.to_dict().items()
                                                if k in ('do_sample', 'temperature', 'top_p', 'top_k',
                                                         'repetition_penalty', 'eos_token_id', 'no_repeat_ngram_size')})
    if runtime['effective_generation_config'].get('repetition_penalty') != 1.0:
        raise SystemExit('repetition_penalty is not 1.0; refusing to collect.')
    rpath = w / 'runtime.json'
    if rpath.exists() and json.loads(rpath.read_text()) != runtime:
        raise SystemExit('Runtime changed; use a new run directory.')
    v1.atomic(rpath, runtime)

    class StopAfterLastStep(StoppingCriteria):
        def __init__(self, prompt_len, n_steps):
            self.prompt_len, self.n_steps, self.fired = prompt_len, n_steps, False

        def __call__(self, input_ids, scores, **kwargs):
            text = tok.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
            self.fired = finished(text, self.n_steps)
            return self.fired

    start, done = time.monotonic(), 0
    for it in items:
        if out_path(w, it).exists():
            continue
        if time.monotonic() - start > max_minutes * 60:
            print('Time limit reached; rerun the same command to resume.', flush=True)
            return
        n_steps = len(it['problem']['steps'])
        cap = cap_for(n_steps)
        chat = tok.apply_chat_template([dict(role='user', content=it['arm']['prompt'])], tokenize=False,
                                       add_generation_prompt=True) + it['arm']['prefill']
        x = tok(chat, return_tensors='pt', add_special_tokens=False)
        stop = StopAfterLastStep(x['input_ids'].shape[1], n_steps)
        torch.manual_seed(it['problem']['seed'])
        with torch.inference_mode():
            out = model.generate(**x, max_new_tokens=cap, generation_config=gc, pad_token_id=tok.eos_token_id,
                                 stopping_criteria=StoppingCriteriaList([stop]))
        ids = out[0, x['input_ids'].shape[1]:]
        stopped_by = 'last_step_rule' if stop.fired else ('cap' if len(ids) >= cap else 'eos')
        save_output(w, design, it, tok.decode(ids, skip_special_tokens=True), int(len(ids)), cap, stopped_by, 'model')
        done += 1
        if done % 10 == 0:
            total = sum(1 for i in items if out_path(w, i).exists())
            print(f'{total}/{len(items)} saved; {(time.monotonic() - start) / 60:.1f} min', flush=True)


def supervise(a):
    import psutil
    prepare(a.decoding, a.n, a.n_corrupt)
    level, swap0 = v1.memorystatus(), psutil.swap_memory().used / 2**30
    if level is None:
        raise SystemExit('Cannot read kern.memorystatus_level; not starting (watchdog would be blind).')
    if level < LIMITS['min_start_memorystatus']:
        raise SystemExit(f'Memory pressure too high to start (level {level}); nothing loaded.')
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'worker', '--decoding', a.decoding,
                              '--n', str(a.n), '--n-corrupt', str(a.n_corrupt), '--max-minutes', str(a.max_minutes)])
    proc, reason = psutil.Process(child.pid), None
    try:
        while child.poll() is None:
            try:
                rss = proc.memory_info().rss / 2**30
            except psutil.NoSuchProcess:
                break
            lv, growth = v1.memorystatus(), psutil.swap_memory().used / 2**30 - swap0
            if lv is not None and lv < LIMITS['min_running_memorystatus']:
                reason = f'memory pressure level {lv}'
            elif growth > LIMITS['max_swap_growth_gib']:
                reason = f'swap grew {growth:.2f} GiB'
            elif rss > LIMITS['max_child_rss_gib']:
                reason = f'worker RSS {rss:.2f} GiB'
            if reason:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                break
            time.sleep(LIMITS['poll_seconds'])
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
    if reason:
        print(f'Watchdog stopped the worker ({reason}). Saved outputs are intact; rerun to resume.')
    elif child.returncode:
        raise SystemExit(child.returncode)


# ----------------------------------------------------------------------------- report
def strata(recs, items_by_key):
    cell = collections.defaultdict(lambda: [0, 0])
    src = collections.Counter()
    comp_written = [0, 0]
    for r in recs:
        prob = items_by_key[(r['format'], r['level'], r['arm'], r['group_id'])]['problem']
        for s in r['label']['steps']:
            if s['cls'] in ('missing', 'unscorable'):
                continue
            kind = 'conditional' if prob['steps'][s['step'] - 1]['kind'] == 'cond' else 'arithmetic'
            cell[kind][1] += 1
            cell[kind][0] += s['cls'] in ('correct', 'propagated_error')
            if kind == 'conditional':
                comp_written[1] += 1
                comp_written[0] += bool(s['diagnosis'].get('comparison_written'))
            if s['cls'] == 'new_error':
                src[s['diagnosis']['error_source']] += 1
    acc = {k: (round(v[0] / v[1], 4) if v[1] else None) for k, v in cell.items()}
    return dict(local_accuracy=acc, scored={k: v[1] for k, v in cell.items()},
                conditional_lines_with_comparison=round(comp_written[0] / comp_written[1], 4) if comp_written[1] else None,
                new_error_sources=dict(src))


def corrupted_summary(recs):
    step2 = collections.Counter(r['label']['steps'][0]['cls'] for r in recs)
    scorable = sum(v for c, v in step2.items() if c not in ('missing', 'unscorable'))
    return dict(n=len(recs), step2_classes=dict(step2),
                scorable_frac=round(scorable / len(recs), 4) if recs else None,
                faithful_propagation_frac=round(step2['propagated_error'] / scorable, 4) if scorable else None,
                recovered_frac=round(step2['recovered'] / scorable, 4) if scorable else None,
                final_wrong_frac=round(sum(not r['label']['final_correct'] for r in recs) / len(recs), 4) if recs else None)


def report(decoding, n, n_corrupt, root=None, quiet=False):
    global HERE
    old = HERE
    if root:
        HERE = Path(root)
    try:
        w, design, items = prepare(decoding, n, n_corrupt)
        by_key = {(it['format'], it['level'], it['arm']['arm'], it['problem']['group_id']): it for it in items}
        cells = collections.defaultdict(lambda: collections.defaultdict(list))
        for it in items:
            p = out_path(w, it)
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            if r['design_hash'] != mb.digest(design) or r['item_hash'] != mb.digest(it):
                raise ValueError(f'Output does not match frozen design/item: {p}')
            if r['label'] != json.loads(json.dumps(mb.label(it['problem'], it['arm'], r['text']))):
                raise ValueError(f'Stored label differs from relabeling: {p}')
            cells[(it['format'], it['level'])][it['arm']['arm']].append(r)
        out = {}
        for fmt in FORMATS:
            for lv in LEVELS:
                arms = cells.get((fmt, lv['name']), {})
                clean, corr = arms.get('clean', []), arms.get('decision_critical', [])
                planned_c, planned_x = n * len(v1.FAMILIES), min(n, n_corrupt) * len(v1.FAMILIES)
                e = dict(format=fmt, level=lv, n_clean=len(clean), n_corrupted=len(corr),
                         complete=len(clean) == planned_c and len(corr) == planned_x)
                if clean:
                    e['pooled'] = v1.summarize(clean, lv['n_steps'])
                    e['by_family'] = {f: v1.summarize([r for r in clean if r['family'] == f], lv['n_steps'])
                                      for f in v1.FAMILIES if any(r['family'] == f for r in clean)}
                    e['strata'] = strata(clean, by_key)
                    e['stopped_by'] = dict(collections.Counter(r['stopped_by'] for r in clean + corr))
                    e['corrupted'] = corrupted_summary(corr)
                    pl, st, cs = e['pooled'], e['strata']['local_accuracy'], e['corrupted']
                    in_band = lambda a: a is not None and GATE['stratum_acc_low'] <= a <= GATE['stratum_acc_high']
                    e['gate'] = dict(
                        collection_complete=e['complete'],
                        local_accuracy_in_band=GATE['local_acc_low'] <= pl['local_step_accuracy'] <= GATE['local_acc_high'],
                        format_ok=pl['missing_problem_frac'] <= GATE['max_missing_problem_frac'],
                        enough_new_error_problems=pl['problems_with_new_error'] >= GATE['min_problems_with_new_error'],
                        conditional_stratum_in_band=in_band(st.get('conditional')),
                        arithmetic_stratum_in_band=in_band(st.get('arithmetic')),
                        new_errors_in_each_family=all(e['by_family'].get(f, {}).get('problems_with_new_error', 0)
                                                      >= GATE['min_new_error_problems_per_family'] for f in v1.FAMILIES),
                        corrupted_scorable=(cs['scorable_frac'] or 0) >= GATE['min_corrupted_scorable'],
                        corrupted_faithful_propagation=(cs['faithful_propagation_frac'] or 0) >= GATE['min_faithful_propagation'])
                    e['gate_pass'] = all(e['gate'].values())
                out[f"{fmt}/{lv['name']}"] = e
        passing = [(abs(e['pooled']['local_step_accuracy'] - GATE['target']), e['level']['n_steps'],
                    FORMATS.index(e['format']), key) for key, e in out.items() if e.get('gate_pass')]
        selected = min(passing)[3] if passing else None
        result = dict(design_hash=mb.digest(design), cells=out, selected_cell=selected, gate=GATE,
                      development_only=True, calibration_or_test_collected=False, note=CMP_NOTE)
        v1.atomic(w / 'report.json', result)
        if selected:
            e = out[selected]
            cfg = {k: v for k, v in e['level'].items() if k != 'name'}
            v1.atomic(w / 'selected_config.json', dict(cfg, answer_format=e['format'], pilot_selected_cell=selected,
                                                       pilot_decoding=decoding, pilot_design_hash=mb.digest(design)))
        if not quiet:
            for key, e in out.items():
                if 'pooled' not in e:
                    print(f'{key}: no outputs yet')
                    continue
                pl, st, cs = e['pooled'], e['strata'], e['corrupted']
                fam = ' '.join(f"{f}:{s['local_step_accuracy']}/{s['problems_with_new_error']}"
                               for f, s in e['by_family'].items())
                print(f"{key:26s} local {pl['local_step_accuracy']} {pl['local_step_accuracy_problem_bootstrap95']}  "
                      f"cond {st['local_accuracy'].get('conditional')} arith {st['local_accuracy'].get('arithmetic')}  "
                      f"[{fam}]  cmp-written {st['conditional_lines_with_comparison']}  missing {pl['missing_problem_frac']}")
                print(f"{'':26s} new-err sources {st['new_error_sources']}  corrupted: step2 {cs['step2_classes']} "
                      f"faithful {cs['faithful_propagation_frac']} recovered {cs['recovered_frac']}  "
                      f"stopped {e['stopped_by']}  pass={e.get('gate_pass')}")
                if not e.get('gate_pass'):
                    print(f"{'':26s} failed: {[k for k, v in e['gate'].items() if not v]}")
            print(f'Selected cell: {selected}' if selected else 'Selected cell: none (Gate 0 not passed)')
        return result
    finally:
        HERE = old


# ----------------------------------------------------------------------------- scripted dry run (tests only)
def fake_text(it, rng, claim_slip=0.25, arith_slip=0.08):
    p, arm = it['problem'], it['arm']
    state, lines = mb.state_after_step1(p, arm['supplied_s1']), []
    for k, op in enumerate(p['steps'][1:], 2):
        if op['kind'] == 'cond':
            rel, t, truth, x, _, _, _ = mb.cmp_line_parts(p, op, state)
            claim = truth if rng.random() > claim_slip else not truth
            branch = ('if_gt' if rel == '>' else 'else') if claim else ('else' if rel == '>' else 'if_gt')
            _, sym, y, _ = mb.eq_parts(p, op, state, branch=branch)
            n_ = mb.compute(x, sym, y)
            lines.append(f"Step {k}: {x} {rel} {t} is {'true' if claim else 'false'}, so {x} {sym} {y} = {n_}")
        else:
            x, sym, y, n_ = mb.eq_parts(p, op, state)
            n_ += rng.choice([-1, 1]) if rng.random() < arith_slip else 0
            lines.append(f'Step {k}: {x} {sym} {y} = {n_}')
        state = {'v': n_}
    return '\n'.join(lines) + '\n'


def dry_run_into(root, n=12, n_corrupt=6, seed=0):
    global HERE
    old, HERE = HERE, Path(root)
    try:
        w, design, items = prepare('greedy', n, n_corrupt)
        rng = random.Random(seed)
        for it in items:
            if not out_path(w, it).exists():
                text = fake_text(it, rng)
                save_output(w, design, it, text, 40, cap_for(len(it['problem']['steps'])), 'scripted', 'scripted_dry_run')
    finally:
        HERE = old
    return report('greedy', n, n_corrupt, root=root, quiet=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['prepare', 'run', 'report', 'worker'])
    ap.add_argument('--decoding', choices=list(v1.DECODING), default='greedy')
    ap.add_argument('--n', type=int, default=30, help='clean problems per family per (format, level) cell')
    ap.add_argument('--n-corrupt', type=int, default=15, help='of those, how many also get the misread-input arm')
    ap.add_argument('--max-minutes', type=float, default=60)
    a = ap.parse_args()
    if not 5 <= a.n <= 500 or not 0 <= a.n_corrupt <= a.n or a.max_minutes <= 0:
        ap.error('--n 5-500, 0 <= --n-corrupt <= --n, positive --max-minutes')
    if a.command == 'prepare':
        w, design, items = prepare(a.decoding, a.n, a.n_corrupt)
        print(f'Frozen v3 design: {len(items)} items -> {w}. No model loaded.')
    elif a.command == 'run':
        supervise(a)
        report(a.decoding, a.n, a.n_corrupt)
    elif a.command == 'worker':
        worker(a.decoding, a.n, a.n_corrupt, a.max_minutes)
    else:
        report(a.decoding, a.n, a.n_corrupt)


if __name__ == '__main__':
    main()
