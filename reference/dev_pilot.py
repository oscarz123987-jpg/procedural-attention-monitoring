"""Clean-arm DEVELOPMENT difficulty pilot for the multistep benchmark (Qwen2.5-0.5B-Instruct, CPU).

Purpose: choose difficulty knobs so that clean-arm local step accuracy is about 65-80% BEFORE any
benchmark is frozen. Uses only 'pilot' seeds (disjoint from dev/calibration/test/heldout_test seeds),
only the clean arm, and only the chain + conditional families. It never generates or reads
calibration/test outcomes and writes no hidden states.

    python dev_pilot.py prepare                 # freeze levels, gate, problems; no model loaded
    python dev_pilot.py run --max-minutes 30    # resumable; parent watchdog never imports torch
    python dev_pilot.py report                  # metrics per level, gate, selection rule
    python dev_pilot.py dry-run                 # scripted fake model, exercises the pipeline (tests)

Gate metric (primary target is new_error, so the gate measures per-operation competence):
  local step accuracy = (correct + propagated_error) / (correct + propagated_error + new_error + recovered)
over scored generated steps 2..n. Global step accuracy and per-position accuracy are reported too.
Selection rule (frozen in design.json): among levels passing every gate check, choose the one whose
local step accuracy is closest to 0.725; ties go to fewer steps. If none passes, nothing is selected:
add a NEW predeclared level in a NEW run directory; never edit a frozen design.

Decoding: greedy by default (errors reflect the model's modal output, not sampling noise), with
repetition_penalty=1.0 and every sampling field set explicitly; `--decoding sampled` matches the
vendored RTHD collector (temperature .7, top_p .9). Each decoding gets its own run directory.
The SAME decoding must be used for the later collection, so choose before freezing.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import multistep_bench as mb

HERE = Path(__file__).resolve().parent
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
FAMILIES = ('chain', 'conditional')
LEVELS = [  # predeclared ladder; overrides on DEFAULT_CONFIG
    dict(name='L1', n_steps=4, add_range=[1, 9], mult_range=[2, 2], bound=200),
    dict(name='L2', n_steps=5, add_range=[1, 15], mult_range=[2, 3], bound=400),
    dict(name='L3', n_steps=6, add_range=[5, 40], mult_range=[2, 4], bound=999),
    dict(name='L4', n_steps=7, add_range=[11, 99], mult_range=[3, 7], bound=2500),
]
GATE = dict(local_acc_low=.65, local_acc_high=.80, target=.725, max_missing_problem_frac=.05,
            min_problems_with_new_error=15)
DECODING = {
    'greedy': dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0),
    'sampled': dict(do_sample=True, temperature=0.7, top_p=0.9, top_k=0, repetition_penalty=1.0),
}
LIMITS = dict(min_start_memorystatus=25, min_running_memorystatus=10, max_swap_growth_gib=0.75,
              max_child_rss_gib=3.0, poll_seconds=0.5)


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def run_dir(decoding, n_per_family):
    return HERE / 'dev_pilot_runs' / f'{decoding}_n{n_per_family}'


def level_cfg(level):
    return dict(mb.DEFAULT_CONFIG, **{k: v for k, v in level.items() if k != 'name'})


def pilot_problems(n_per_family):
    """Clean-arm pilot items for every level. Seeds: pilot offset + level block + index."""
    items = []
    for li, level in enumerate(LEVELS):
        cfg = level_cfg(level)
        for fam in FAMILIES:
            for i in range(n_per_family):
                seed = cfg['seed'] + mb.ROLE_OFFSETS['pilot'] + li * 100_000 + i
                p = mb.make_problem(fam, seed, cfg, 'pilot')
                arm = next(a for a in mb.make_arms(p, cfg) if a['arm'] == 'clean')
                items.append(dict(level=level['name'], problem=p, arm=arm))
    return items


def cap_for(n_steps):
    return 12 * n_steps + 24  # ~6-8 tokens per "Step k: N" line plus slack; recorded, never silently raised


def prepare(decoding, n_per_family):
    w = run_dir(decoding, n_per_family)
    items = pilot_problems(n_per_family)
    design = dict(model=MODEL, decoding=decoding, decoding_settings=DECODING[decoding], levels=LEVELS, gate=GATE,
                  families=list(FAMILIES), n_per_family=n_per_family, arm='clean', role='pilot',
                  seed_offset=mb.ROLE_OFFSETS['pilot'], items_hash=mb.digest(items), label_contract=mb.LABEL_CONTRACT,
                  benchmark_schema=mb.SCHEMA, caps={lv['name']: cap_for(lv['n_steps']) for lv in LEVELS},
                  selection='Closest local step accuracy to gate.target among levels passing every check; ties -> fewer steps.',
                  exclusions='No calibration/test/heldout outcomes. Clean arm only. No hidden states saved.')
    w.mkdir(parents=True, exist_ok=True)
    path = w / 'design.json'
    if path.exists() and json.loads(path.read_text()) != design:
        raise SystemExit('Frozen pilot design differs. Use a new run directory (different --n or decoding) '
                         'or restore the original settings; frozen designs are never edited.')
    atomic(path, design)
    return w, design, items


def out_path(w, item):
    return w / 'outputs' / item['level'] / f"{item['problem']['group_id']}.json"


def save_output(w, design, item, text, n_tokens, cap, source):
    lab = mb.label(item['problem'], item['arm'], text)
    rec = dict(level=item['level'], group_id=item['problem']['group_id'], family=item['problem']['family'],
               design_hash=mb.digest(design), item_hash=mb.digest(item), text=text, n_tokens=n_tokens, cap=cap,
               hit_cap=n_tokens >= cap, generation_source=source, label=lab)
    p = out_path(w, item)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic(p, rec)


# ----------------------------------------------------------------------------- model worker (child)
def worker(decoding, n_per_family, max_minutes):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    w, design, items = prepare(decoding, n_per_family)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    # Checkpoint precision ('auto' = bf16 for this snapshot), as in the earlier CPU runs (~1.2 GiB RSS).
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype='auto').eval()
    gc = model.generation_config.__class__.from_dict(model.generation_config.to_dict())
    for k, v in DECODING[decoding].items():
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
        raise SystemExit('Runtime (model revision / library versions / generation config) changed; use a new run dir.')
    atomic(rpath, runtime)
    start, done = time.monotonic(), 0
    for item in items:
        if out_path(w, item).exists():
            continue
        if time.monotonic() - start > max_minutes * 60:
            print('Time limit reached; rerun the same command to resume.', flush=True)
            return
        n_steps = len(item['problem']['steps'])
        cap = cap_for(n_steps)
        chat = tok.apply_chat_template([dict(role='user', content=item['arm']['prompt'])], tokenize=False,
                                       add_generation_prompt=True) + item['arm']['prefill']
        x = tok(chat, return_tensors='pt', add_special_tokens=False)
        torch.manual_seed(item['problem']['seed'])
        with torch.inference_mode():
            out = model.generate(**x, max_new_tokens=cap, generation_config=gc, pad_token_id=tok.eos_token_id)
        ids = out[0, x['input_ids'].shape[1]:]
        save_output(w, design, item, tok.decode(ids, skip_special_tokens=True), int(len(ids)), cap, 'model')
        done += 1
        if done % 10 == 0:
            total = sum(1 for it in items if out_path(w, it).exists())
            print(f'{total}/{len(items)} saved; {(time.monotonic() - start) / 60:.1f} min', flush=True)


# ----------------------------------------------------------------------------- watchdog (parent, no torch)
def memorystatus():
    try:
        r = subprocess.run(['sysctl', '-n', 'kern.memorystatus_level'], capture_output=True, text=True, timeout=2)
        return int(r.stdout.strip())
    except Exception:
        return None


def supervise(a):
    import psutil
    prepare(a.decoding, a.n)
    level, swap0 = memorystatus(), psutil.swap_memory().used / 2**30
    if level is None:
        raise SystemExit('Cannot read kern.memorystatus_level; not starting (watchdog would be blind).')
    if level < LIMITS['min_start_memorystatus']:
        raise SystemExit(f'Memory pressure too high to start (level {level}); nothing loaded.')
    cmd = [sys.executable, str(Path(__file__).resolve()), 'worker', '--decoding', a.decoding, '--n', str(a.n),
           '--max-minutes', str(a.max_minutes)]
    child = subprocess.Popen(cmd)
    proc, reason = psutil.Process(child.pid), None
    try:
        while child.poll() is None:
            try:
                rss = proc.memory_info().rss / 2**30
            except psutil.NoSuchProcess:
                break
            lv, growth = memorystatus(), psutil.swap_memory().used / 2**30 - swap0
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
def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def problem_bootstrap(per_problem, n=2000, seed=0):
    """CI for pooled local step accuracy, resampling whole problems (steps within a problem are correlated)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [per_problem[rng.randrange(len(per_problem))] for _ in per_problem]
        ok, tot = sum(x[0] for x in s), sum(x[1] for x in s)
        if tot:
            vals.append(ok / tot)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 4), round(vals[int(.975 * len(vals)) - 1], 4)] if vals else None


def summarize(recs, n_steps):
    local_ok = {'correct', 'propagated_error'}
    scored = {'correct', 'propagated_error', 'new_error', 'recovered'}
    per_problem, pos = [], {k: [0, 0] for k in range(2, n_steps + 1)}
    cls_counts = {c: 0 for c in mb.CLASSES}
    first_new = {}
    for r in recs:
        steps = r['label']['steps']
        ok = sum(s['cls'] in local_ok for s in steps)
        tot = sum(s['cls'] in scored for s in steps)
        per_problem.append((ok, tot))
        for s in steps:
            cls_counts[s['cls']] += 1
            if s['cls'] in scored:
                pos[s['step']][1] += 1
                pos[s['step']][0] += s['cls'] in local_ok
        f = r['label']['first_new_error_step']
        first_new[str(f)] = first_new.get(str(f), 0) + 1
    ok, tot = sum(x[0] for x in per_problem), sum(x[1] for x in per_problem)
    glob = cls_counts['correct'] + cls_counts['recovered']
    return dict(
        n_problems=len(recs), scored_steps=tot,
        local_step_accuracy=round(ok / tot, 4) if tot else None,
        local_step_accuracy_problem_bootstrap95=problem_bootstrap(per_problem),
        global_step_accuracy=round(glob / tot, 4) if tot else None,
        new_error_steps=cls_counts['new_error'], class_counts=cls_counts,
        per_position_local_accuracy={str(k): (round(v[0] / v[1], 3) if v[1] else None) for k, v in pos.items()},
        problems_with_new_error=sum(r['label']['first_new_error_step'] is not None for r in recs),
        missing_problem_frac=round(sum(not r['label']['complete'] for r in recs) / len(recs), 4) if recs else None,
        first_new_error_step_counts=first_new,
        cap_hits=sum(r['hit_cap'] for r in recs), mean_tokens=round(sum(r['n_tokens'] for r in recs) / len(recs), 1),
        stray_line_problems=sum(r['label']['stray_lines'] > 0 for r in recs))


def report(decoding, n_per_family, quiet=False):
    w, design, items = prepare(decoding, n_per_family)
    by_level = {}
    for item in items:
        p = out_path(w, item)
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r['design_hash'] != mb.digest(design) or r['item_hash'] != mb.digest(item):
            raise ValueError(f'Output does not match the frozen design/item: {p}')
        if r['label'] != json.loads(json.dumps(mb.label(item['problem'], item['arm'], r['text']))):
            raise ValueError(f'Stored label differs from relabeling: {p}')
        by_level.setdefault(item['level'], []).append(r)
    levels = {}
    for lv in LEVELS:
        recs = by_level.get(lv['name'], [])
        expected = n_per_family * len(FAMILIES)
        entry = dict(config=lv, complete=len(recs) == expected, n_collected=len(recs), n_planned=expected)
        if recs:
            entry['pooled'] = summarize(recs, lv['n_steps'])
            entry['by_family'] = {f: summarize([r for r in recs if r['family'] == f], lv['n_steps'])
                                  for f in FAMILIES if any(r['family'] == f for r in recs)}
            pooled = entry['pooled']
            acc = pooled['local_step_accuracy']
            entry['gate'] = dict(
                collection_complete=entry['complete'],
                local_accuracy_in_band=acc is not None and GATE['local_acc_low'] <= acc <= GATE['local_acc_high'],
                format_ok=pooled['missing_problem_frac'] <= GATE['max_missing_problem_frac'],
                enough_new_error_problems=pooled['problems_with_new_error'] >= GATE['min_problems_with_new_error'])
            entry['gate_pass'] = all(entry['gate'].values())
        levels[lv['name']] = entry
    passing = [(abs(e['pooled']['local_step_accuracy'] - GATE['target']), e['config']['n_steps'], n)
               for n, e in levels.items() if e.get('gate_pass')]
    selected = min(passing)[2] if passing else None
    result = dict(design_hash=mb.digest(design), decoding=decoding, levels=levels, selected_level=selected,
                  gate=GATE, development_only=True, calibration_or_test_collected=False,
                  note='Pilot seeds are disjoint from every benchmark role. Local accuracy counts propagated_error as '
                       'locally correct (right operation on an inherited value). Step-level Wilson intervals would '
                       'ignore within-problem correlation, so the interval resamples whole problems.')
    atomic(w / 'report.json', result)
    if selected:
        lv = next(l for l in LEVELS if l['name'] == selected)
        cfg = {k: v for k, v in lv.items() if k != 'name'}
        atomic(w / 'selected_config.json', dict(cfg, pilot_selected_level=selected, pilot_decoding=decoding,
                                                pilot_design_hash=mb.digest(design)))
    if not quiet:
        for n, e in levels.items():
            if 'pooled' not in e:
                print(f'{n}: no outputs yet')
                continue
            pl = e['pooled']
            fam = '  '.join(f"{f} {s['local_step_accuracy']}" for f, s in e['by_family'].items())
            print(f"{n}: {e['n_collected']}/{e['n_planned']}  local acc {pl['local_step_accuracy']} "
                  f"{pl['local_step_accuracy_problem_bootstrap95']}  ({fam})  global {pl['global_step_accuracy']}  "
                  f"new-error problems {pl['problems_with_new_error']}  missing {pl['missing_problem_frac']}  "
                  f"pass={e.get('gate_pass')}")
        print(f'Selected level: {selected}' + (f'  -> {w / "selected_config.json"}' if selected else
                                               '  (none: add a new predeclared level in a new run directory)'))
    return result


# ----------------------------------------------------------------------------- scripted dry run (no model)
def fake_text(item, slip_prob, rng):
    """Faithful continuation with random local slips, then faithful from the slipped value."""
    p, arm = item['problem'], item['arm']
    state = mb.state_after_step1(p, arm['supplied_s1'])
    lines = []
    for k, op in enumerate(p['steps'][1:], 2):
        if p['family'] == 'two_register':
            v = mb.apply_reg(op, state)[op['target']]
        else:
            v = mb.apply_op(op, state['v'])
        if rng.random() < slip_prob:
            v += rng.choice([-2, -1, 1, 2])
        if p['family'] == 'two_register':
            state[op['target']] = v
        else:
            state = {'v': v}
        lines.append(f'Step {k}: {v}')
    return '\n'.join(lines) + '\n'


def dry_run_into(w_root, n_per_family=20, slip_by_level=(0.05, 0.25, 0.45, 0.6), seed=0):
    """Run the full pipeline with a scripted generator into an alternative root directory."""
    global HERE
    old, HERE = HERE, Path(w_root)
    try:
        w, design, items = prepare('greedy', n_per_family)
        rng = random.Random(seed)
        slip = {lv['name']: s for lv, s in zip(LEVELS, slip_by_level)}
        for item in items:
            if out_path(w, item).exists():
                continue
            text = fake_text(item, slip[item['level']], rng)
            cap = cap_for(len(item['problem']['steps']))
            save_output(w, design, item, text, n_tokens=len(text) // 3, cap=cap, source='scripted_dry_run')
        return report('greedy', n_per_family, quiet=True)
    finally:
        HERE = old


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['prepare', 'run', 'report', 'worker', 'dry-run'])
    ap.add_argument('--decoding', choices=list(DECODING), default='greedy')
    ap.add_argument('--n', type=int, default=50, help='pilot problems per family per level')
    ap.add_argument('--max-minutes', type=float, default=30)
    a = ap.parse_args()
    if not 5 <= a.n <= 500 or a.max_minutes <= 0:
        ap.error('--n must be 5-500 and --max-minutes positive')
    if a.command == 'prepare':
        w, design, items = prepare(a.decoding, a.n)
        print(f'Frozen pilot design: {len(items)} clean-arm items across {len(LEVELS)} levels -> {w}. No model loaded.')
    elif a.command == 'run':
        supervise(a)
        report(a.decoding, a.n)
    elif a.command == 'worker':
        worker(a.decoding, a.n, a.max_minutes)
    elif a.command == 'report':
        report(a.decoding, a.n)
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r = dry_run_into(d)
        for n, e in r['levels'].items():
            print(n, e['pooled']['local_step_accuracy'], 'pass' if e['gate_pass'] else 'fail')
        print('selected', r['selected_level'], '(scripted generator; NOT a model result)')


if __name__ == '__main__':
    main()
