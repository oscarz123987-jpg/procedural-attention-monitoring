"""Dev pilot v2: equation answer format (Qwen2.5-0.5B-Instruct, CPU). v1 is kept frozen and untouched.

Why: the v1 greedy pilot failed Gate 0 (L1 local accuracy 36%), and the error audit showed outputs that
look like number sequences unrelated to the instructions (e.g. 0 -> 10, 20, 30 for "x2, x2, +3"), with
few echoed operands, wrong operations or off-by-small slips. Hypothesis, not established: the model
fails to bind each answer line to its instruction when the arithmetic is implicit. v2 asks each line to
carry its own computation, "Step k: <input> <op> <operand> = <result>", with instructions labeled
"Operation k" so instruction and answer lines no longer share a format.

Design (frozen in design.json, its own run directory):
  formats  equation, equation_example (one fixed worked example with unrelated numbers)
  levels   L1-L3 from v1 (L4 dropped: 2-6% local accuracy in v1)
  items    clean arm, chain + conditional, --n per family per cell, NEW pilot seeds disjoint from v1
           and from every benchmark role
Gate and metric identical to v1: local step accuracy in [0.65, 0.80], incomplete problems <= 5%,
>= 15 problems with a new error, complete collection. Step classes are decided by the written RESULT
only, exactly as in v1; equation parts add diagnoses (input copy / branch / operation / arithmetic).
Selection: among passing (format, level) cells, closest to 0.725; ties -> fewer steps -> 'equation'
(no example). Nothing passes -> nothing is selected.

    python dev_pilot_v2.py prepare
    python dev_pilot_v2.py run --max-minutes 45      # resumable, same watchdog limits as v1
    python dev_pilot_v2.py report
"""
import argparse
import collections
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import dev_pilot as v1
import multistep_bench as mb

HERE = Path(__file__).resolve().parent
FORMATS = ('equation', 'equation_example')
LEVELS = v1.LEVELS[:3]
SEED_BLOCK = 600_000          # inside the pilot range; v1 used offsets < 400_000
GATE = v1.GATE
LIMITS = v1.LIMITS


def cap_for(n_steps):
    return 20 * n_steps + 24  # equation lines are ~12-16 tokens; recorded, never silently raised


def pilot_items(n_per_family):
    items = []
    for fi, fmt in enumerate(FORMATS):
        for li, level in enumerate(LEVELS):
            cfg = v1.level_cfg(level)
            for fam in v1.FAMILIES:
                for i in range(n_per_family):
                    seed = cfg['seed'] + mb.ROLE_OFFSETS['pilot'] + SEED_BLOCK + fi * 100_000 + li * 10_000 + i
                    p = mb.make_problem(fam, seed, cfg, 'pilot')
                    arm = next(a for a in mb.make_arms(p, cfg, fmt) if a['arm'] == 'clean')
                    items.append(dict(format=fmt, level=level['name'], problem=p, arm=arm))
    return items


def run_dir(decoding, n):
    return HERE / 'dev_pilot_runs' / f'v2_{decoding}_n{n}'


def prepare(decoding, n):
    w, items = run_dir(decoding, n), pilot_items(n)
    design = dict(version=2, model=v1.MODEL, decoding=decoding, decoding_settings=v1.DECODING[decoding],
                  formats=list(FORMATS), levels=LEVELS, gate=GATE, families=list(v1.FAMILIES), n_per_family=n,
                  arm='clean', role='pilot', seed_offset=mb.ROLE_OFFSETS['pilot'] + SEED_BLOCK,
                  items_hash=mb.digest(items), label_contract=mb.LABEL_CONTRACT, benchmark_schema=mb.SCHEMA,
                  caps={lv['name']: cap_for(lv['n_steps']) for lv in LEVELS},
                  motivation='v1 greedy pilot failed Gate 0; error audit suggested outputs unbound to instructions.',
                  selection='Closest local accuracy to gate.target among passing cells; ties -> fewer steps -> equation.',
                  exclusions='No calibration/test/heldout outcomes. Clean arm only. No hidden states saved.')
    w.mkdir(parents=True, exist_ok=True)
    path = w / 'design.json'
    if path.exists() and json.loads(path.read_text()) != design:
        raise SystemExit('Frozen v2 design differs; use a new run directory. Frozen designs are never edited.')
    v1.atomic(path, design)
    return w, design, items


def out_path(w, it):
    return w / 'outputs' / it['format'] / it['level'] / f"{it['problem']['group_id']}.json"


def save_output(w, design, it, text, n_tokens, cap, source):
    rec = dict(format=it['format'], level=it['level'], group_id=it['problem']['group_id'],
               family=it['problem']['family'], design_hash=mb.digest(design), item_hash=mb.digest(it), text=text,
               n_tokens=n_tokens, cap=cap, hit_cap=n_tokens >= cap, generation_source=source,
               label=mb.label(it['problem'], it['arm'], text))
    p = out_path(w, it)
    p.parent.mkdir(parents=True, exist_ok=True)
    v1.atomic(p, rec)


def worker(decoding, n, max_minutes):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    w, design, items = prepare(decoding, n)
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
    start, done = time.monotonic(), 0
    for it in items:
        if out_path(w, it).exists():
            continue
        if time.monotonic() - start > max_minutes * 60:
            print('Time limit reached; rerun the same command to resume.', flush=True)
            return
        cap = cap_for(len(it['problem']['steps']))
        chat = tok.apply_chat_template([dict(role='user', content=it['arm']['prompt'])], tokenize=False,
                                       add_generation_prompt=True) + it['arm']['prefill']
        x = tok(chat, return_tensors='pt', add_special_tokens=False)
        torch.manual_seed(it['problem']['seed'])
        with torch.inference_mode():
            out = model.generate(**x, max_new_tokens=cap, generation_config=gc, pad_token_id=tok.eos_token_id)
        ids = out[0, x['input_ids'].shape[1]:]
        save_output(w, design, it, tok.decode(ids, skip_special_tokens=True), int(len(ids)), cap, 'model')
        done += 1
        if done % 10 == 0:
            total = sum(1 for i in items if out_path(w, i).exists())
            print(f'{total}/{len(items)} saved; {(time.monotonic() - start) / 60:.1f} min', flush=True)


def supervise(a):
    import psutil
    prepare(a.decoding, a.n)
    level, swap0 = v1.memorystatus(), psutil.swap_memory().used / 2**30
    if level is None:
        raise SystemExit('Cannot read kern.memorystatus_level; not starting (watchdog would be blind).')
    if level < LIMITS['min_start_memorystatus']:
        raise SystemExit(f'Memory pressure too high to start (level {level}); nothing loaded.')
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'worker', '--decoding', a.decoding,
                              '--n', str(a.n), '--max-minutes', str(a.max_minutes)])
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


def equation_stats(recs):
    scored = [s for r in recs for s in r['label']['steps'] if s['cls'] not in ('missing', 'unscorable')]
    src = collections.Counter(s['diagnosis']['error_source'] for s in scored if s['cls'] == 'new_error')
    eq = sum(s['diagnosis']['equation_written'] for s in scored)
    return dict(scored_lines=len(scored), equation_lines_frac=round(eq / len(scored), 4) if scored else None,
                new_error_sources=dict(src))


def report(decoding, n, root=None, quiet=False):
    global HERE
    old = HERE
    if root:
        HERE = Path(root)
    try:
        w, design, items = prepare(decoding, n)
        cells = collections.defaultdict(list)
        for it in items:
            p = out_path(w, it)
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            if r['design_hash'] != mb.digest(design) or r['item_hash'] != mb.digest(it):
                raise ValueError(f'Output does not match frozen design/item: {p}')
            if r['label'] != json.loads(json.dumps(mb.label(it['problem'], it['arm'], r['text']))):
                raise ValueError(f'Stored label differs from relabeling: {p}')
            cells[(it['format'], it['level'])].append(r)
        out = {}
        for fmt in FORMATS:
            for lv in LEVELS:
                recs, planned = cells.get((fmt, lv['name']), []), n * len(v1.FAMILIES)
                e = dict(format=fmt, level=lv, n_collected=len(recs), n_planned=planned, complete=len(recs) == planned)
                if recs:
                    e['pooled'] = v1.summarize(recs, lv['n_steps'])
                    e['by_family'] = {f: v1.summarize([r for r in recs if r['family'] == f], lv['n_steps'])
                                      for f in v1.FAMILIES if any(r['family'] == f for r in recs)}
                    e['equation'] = equation_stats(recs)
                    pl, acc = e['pooled'], e['pooled']['local_step_accuracy']
                    e['gate'] = dict(collection_complete=e['complete'],
                                     local_accuracy_in_band=acc is not None and GATE['local_acc_low'] <= acc <= GATE['local_acc_high'],
                                     format_ok=pl['missing_problem_frac'] <= GATE['max_missing_problem_frac'],
                                     enough_new_error_problems=pl['problems_with_new_error'] >= GATE['min_problems_with_new_error'])
                    e['gate_pass'] = all(e['gate'].values())
                out[f"{fmt}/{lv['name']}"] = e
        passing = [(abs(e['pooled']['local_step_accuracy'] - GATE['target']), e['level']['n_steps'],
                    FORMATS.index(e['format']), key) for key, e in out.items() if e.get('gate_pass')]
        selected = min(passing)[3] if passing else None
        result = dict(design_hash=mb.digest(design), cells=out, selected_cell=selected, gate=GATE,
                      development_only=True, calibration_or_test_collected=False,
                      note='Classes come from the written result only. Equation diagnoses are descriptive. '
                           'Local accuracy counts propagated_error as locally correct.')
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
                pl, eq = e['pooled'], e['equation']
                fam = '  '.join(f"{f} {s['local_step_accuracy']}" for f, s in e['by_family'].items())
                print(f"{key:24s} {e['n_collected']}/{e['n_planned']}  local {pl['local_step_accuracy']} "
                      f"{pl['local_step_accuracy_problem_bootstrap95']} ({fam})  global {pl['global_step_accuracy']}  "
                      f"eq-lines {eq['equation_lines_frac']}  new-err sources {eq['new_error_sources']}  "
                      f"missing {pl['missing_problem_frac']}  pass={e.get('gate_pass')}")
            print(f'Selected cell: {selected}' if selected else 'Selected cell: none (Gate 0 not passed)')
        return result
    finally:
        HERE = old


def fake_text(it, rng, slip=0.2, copy_slip=0.1):
    """Scripted equation-format output with arithmetic slips and input-copy slips (tests only)."""
    p, arm = it['problem'], it['arm']
    state, lines = mb.state_after_step1(p, arm['supplied_s1']), []
    for k, op in enumerate(p['steps'][1:], 2):
        x, sym, y, _ = mb.eq_parts(p, op, state)
        if rng.random() < copy_slip:
            x += 1
        n = mb.compute(x, sym, y) + (rng.choice([-1, 1]) if rng.random() < slip else 0)
        lines.append(f'Step {k}: {x} {sym} {y} = {n}')
        state = {'v': n} if p['family'] != 'two_register' else dict(state, **{op['target']: n})
    return '\n'.join(lines) + '\n'


def dry_run_into(root, n=10, seed=0):
    global HERE
    old, HERE = HERE, Path(root)
    try:
        w, design, items = prepare('greedy', n)
        rng = random.Random(seed)
        for it in items:
            if not out_path(w, it).exists():
                save_output(w, design, it, fake_text(it, rng), 30, cap_for(len(it['problem']['steps'])), 'scripted_dry_run')
    finally:
        HERE = old
    return report('greedy', n, root=root, quiet=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['prepare', 'run', 'report', 'worker'])
    ap.add_argument('--decoding', choices=list(v1.DECODING), default='greedy')
    ap.add_argument('--n', type=int, default=30, help='pilot problems per family per (format, level) cell')
    ap.add_argument('--max-minutes', type=float, default=45)
    a = ap.parse_args()
    if not 5 <= a.n <= 500 or a.max_minutes <= 0:
        ap.error('--n must be 5-500 and --max-minutes positive')
    if a.command == 'prepare':
        w, design, items = prepare(a.decoding, a.n)
        print(f'Frozen v2 design: {len(items)} clean-arm items -> {w}. No model loaded.')
    elif a.command == 'run':
        supervise(a)
        report(a.decoding, a.n)
    elif a.command == 'worker':
        worker(a.decoding, a.n, a.max_minutes)
    else:
        report(a.decoding, a.n)


if __name__ == '__main__':
    main()
