"""Frozen benchmark items, storage paths, sealing and loading (no torch; analysis scripts import this).

Benchmark = the v3-selected configuration (equation_cmp_example / L1 + flags), verified against the
v3 pilot design hash. Problems use the benchmark role seeds (disjoint from every pilot), and any problem
whose exact content (family, start, operations) already appeared in a pilot or an earlier role is
skipped, so no split contains a duplicate of another. Seeds for which the generator cannot satisfy
distinct_branches are also skipped (counted in design['duplicate_problems_skipped'] under
'<role>/<family>/no_distinct_branches'); the generator itself is unchanged so the v3 pilot stays frozen.

Sealing: calibration, test and heldout_test outputs are written under outputs/sealed/ and can only be
loaded after FROZEN.json exists in the run directory and lists that role in 'unsealed_roles'. Every
sealed load is appended to access_log.jsonl. Collection status reports only completion counts for
sealed roles, never labels or accuracies.
"""
import collections
import hashlib
import json
import time
from pathlib import Path

import multistep_bench as mb

HERE = Path(__file__).resolve().parent
PILOT_DESIGN_HASH = '603ff9209de935367206337a1f0cfd72c61e0032be3a86b7e5e101eed738e6ae'
PILOT_FORMAT = 'equation_cmp_example'
SELECTED_DEFAULT = HERE / 'dev_pilot_runs' / 'v3_greedy_n30_c15' / 'selected_config.json'
CFG_KEYS = ('n_steps', 'add_range', 'mult_range', 'bound', 'distinct_branches', 'cond_phrasing', 'corruption')
ROLES = ('dev', 'calibration', 'test', 'heldout_test')
SEALED = ('calibration', 'test', 'heldout_test')
SIZES = dict(dev=(400, 200), calibration=(300, 150), test=(300, 150), heldout_test=(300, 150))  # per family
CORRUPT_ARMS = ('irrelevant', 'decision_critical')
LAYERS = (6, 12, 18)                 # hidden_states indices (block outputs) of the 24-block 0.5B model
STATS = ('p_chosen', 'p_max', 'entropy', 'margin')


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(p):
    # gt/le phrasing reverses presentation, not the underlying transition.
    steps = [{k: v for k, v in op.items() if k != 'phrasing'} for op in p['steps']]
    return json.dumps([p['family'], p['start'], steps], sort_keys=True)


def load_selected(path):
    sel = json.loads(Path(path).read_text())
    if sel.get('pilot_design_hash') != PILOT_DESIGN_HASH:
        raise SystemExit(f'selected_config pilot hash {sel.get("pilot_design_hash")} != frozen v3 pilot hash.')
    if sel.get('answer_format') != PILOT_FORMAT or sel.get('pilot_selected_cell') != f'{PILOT_FORMAT}/L1':
        raise SystemExit('selected_config does not describe the frozen v3 selection (equation_cmp_example/L1).')
    missing = [k for k in CFG_KEYS if k not in sel]
    if missing:
        raise SystemExit(f'selected_config lacks {missing}')
    cfg = dict(mb.DEFAULT_CONFIG, **{k: sel[k] for k in CFG_KEYS})
    return sel, cfg


def pilot_signatures():
    import dev_pilot as v1
    import dev_pilot_v2 as v2
    import dev_pilot_v3 as v3
    items = v1.pilot_problems(50) + v2.pilot_items(30) + v3.pilot_items(30, 15)
    return {signature(it['problem']) for it in items}


def build_items(cfg, fmt, sizes=SIZES, seen=None):
    seen = set(seen or ())
    items, skipped = [], collections.Counter()
    for role in ROLES:
        fams = [cfg['heldout_family']] if role == 'heldout_test' else list(cfg['dev_families'])
        n_clean, n_corrupt = sizes[role]
        per_fam = {f: [] for f in fams}
        for fam in fams:
            i = 0
            while len(per_fam[fam]) < n_clean:
                try:
                    p = mb.make_problem(fam, cfg['seed'] + mb.ROLE_OFFSETS[role] + i, cfg, role)
                except ValueError as e:              # distinct_branches could not be satisfied for this seed
                    if 'distinct conditional branches' not in str(e):
                        raise
                    i += 1
                    skipped[f'{role}/{fam}/no_distinct_branches'] += 1
                    continue
                i += 1
                if signature(p) in seen:
                    skipped[f'{role}/{fam}'] += 1
                    continue
                seen.add(signature(p))
                per_fam[fam].append(p)
        for idx in range(n_clean):                    # interleave families so partial runs stay balanced
            for fam in fams:
                p = per_fam[fam][idx]
                arms = {a['arm']: a for a in mb.make_arms(p, cfg, fmt)}
                for arm in ('clean',) + (CORRUPT_ARMS if idx < n_corrupt else ()):
                    items.append(dict(role=role, problem=p, arm=arms[arm]))
    return items, dict(skipped)


def item_key(it):
    return f"{it['role']}/{it['arm']['arm']}/{it['problem']['group_id']}"


def cap_for(n_steps):
    return 28 * n_steps + 24                          # same cap rule as the v3 pilot


def prepare(run, selected_path=SELECTED_DEFAULT, controls_path=None, sizes=SIZES, layers=LAYERS, seen=None):
    run = Path(run)
    sel, cfg = load_selected(selected_path)
    items, skipped = build_items(cfg, PILOT_FORMAT, sizes, pilot_signatures() if seen is None else seen)
    design = dict(version=1, model='Qwen/Qwen2.5-0.5B-Instruct', decoding='greedy', repetition_penalty=1.0,
                  answer_format=PILOT_FORMAT, config=cfg, selected_config_sha256=file_sha(selected_path),
                  pilot_design_hash=PILOT_DESIGN_HASH, sizes_per_family={r: list(v) for r, v in sizes.items()},
                  arms=['clean'] + list(CORRUPT_ARMS), hidden_layers=list(layers), stats=list(STATS),
                  cap=cap_for(cfg['n_steps']), items_hash=sha(items), n_items=len(items),
                  duplicate_problems_skipped=skipped, sealed_roles=list(SEALED),
                  controls_sha256=file_sha(controls_path) if controls_path else None,
                  source_sha256={name: file_sha(HERE / name) for name in
                                 ('bench_data.py', 'bench_collect.py', 'multistep_bench.py', 'dev_pilot_v3.py')},
                  decoding_settings=dict(do_sample=False, repetition_penalty=1.0,
                                         temperature=None, top_p=None, top_k=None),
                  label_contract=mb.LABEL_CONTRACT, benchmark_schema=mb.SCHEMA,
                  notes='heldout_test (two_register) was not piloted in this format; its competence is unknown. '
                        'Sealed roles are generated now and opened only after the detector is frozen.')
    run.mkdir(parents=True, exist_ok=True)
    path = run / 'design.json'
    if path.exists():
        if json.loads(path.read_text()) != design:
            raise SystemExit('Frozen benchmark design differs; use a new run directory. Frozen designs are never edited.')
    else:
        (run / 'items.jsonl').write_text(''.join(json.dumps(it) + '\n' for it in items))
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(design, indent=2))
        tmp.replace(path)
    return design, items


def out_paths(run, it):
    sub = Path('outputs') / ('sealed' if it['role'] in SEALED else '') / it['role'] / it['arm']['arm']
    base = Path(run) / sub / it['problem']['group_id']
    return base.with_suffix('.json'), base.with_suffix('.npz')


def load_items(run):
    design = json.loads((Path(run) / 'design.json').read_text())
    for name, expected in design.get('source_sha256', {}).items():
        if file_sha(HERE / name) != expected:
            raise ValueError(f'Collection source changed since freezing: {name}')
    items = [json.loads(x) for x in (Path(run) / 'items.jsonl').read_text().splitlines() if x.strip()]
    if sha(items) != design['items_hash']:
        raise ValueError('items.jsonl does not match the frozen design')
    return design, items


def check_unsealed(run, role, purpose):
    if role not in SEALED:
        return
    frozen = Path(run) / 'FROZEN.json'
    if not frozen.exists():
        raise PermissionError(f'{role} is sealed: no FROZEN.json in {run}. Freeze the detector first.')
    f = json.loads(frozen.read_text())
    if role not in f.get('unsealed_roles', []) or not f.get('frozen_detector_sha256'):
        raise PermissionError(f'{role} is not listed as unsealed in FROZEN.json (or no frozen detector hash).')
    with (Path(run) / 'access_log.jsonl').open('a') as fh:
        fh.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), role=role, purpose=purpose,
                                 frozen_sha256=file_sha(frozen))) + '\n')


def load_outputs(run, role, purpose='analysis', with_hidden=False):
    """Records for one role with labels (and token states for both targets) computed from the stored text.
    Sealed roles require FROZEN.json; each access is logged."""
    check_unsealed(run, role, purpose)
    design, items = load_items(run)
    recs = []
    for it in items:
        if it['role'] != role:
            continue
        jp, npz = out_paths(run, it)
        if not jp.exists():
            continue
        r = json.loads(jp.read_text())
        if r['item_hash'] != sha(it) or r['design_hash'] != sha(design):
            raise ValueError(f'Output does not match the frozen design/item: {jp}')
        r['problem'], r['arm'] = it['problem'], it['arm']
        r['label'] = mb.label(it['problem'], it['arm'], r['text'])
        if r['token_spans'] is None:
            r['token_states'] = None           # recorded at collection; text-level labels remain valid
        else:
            spans = [tuple(s) for s in r['token_spans']]
            r['token_states'] = {t: mb.token_states(r['label'], spans, target=t) for t in ('new', 'global')}
        if with_hidden:
            import numpy as np
            with np.load(npz) as z:
                r['hidden'] = {k: z[k] for k in z.files}
        recs.append(r)
    return recs


def status(run):
    design, items = load_items(run)
    done = collections.Counter()
    total = collections.Counter()
    for it in items:
        k = (it['role'], it['arm']['arm'])
        total[k] += 1
        done[k] += out_paths(run, it)[0].exists()
    rows = {f'{r}/{a}': f'{done[(r, a)]}/{total[(r, a)]}' for (r, a) in sorted(total, key=lambda x: (ROLES.index(x[0]), x[1]))}
    out = dict(completion=rows, items_done=sum(done.values()), items_total=sum(total.values()))
    dev_clean = [r for r in load_outputs(run, 'dev') if r['arm']['arm'] == 'clean']
    if dev_clean:
        local_ok = scored = 0
        for r in dev_clean:
            for s in r['label']['steps']:
                if s['cls'] in ('correct', 'propagated_error', 'new_error', 'recovered'):
                    scored += 1
                    local_ok += s['cls'] in ('correct', 'propagated_error')
        out['dev_clean'] = dict(
            n=len(dev_clean), local_step_accuracy=round(local_ok / scored, 4) if scored else None,
            problems_with_new_error=sum(r['label']['first_new_error_step'] is not None for r in dev_clean),
            incomplete=sum(not r['label']['complete'] for r in dev_clean),
            stopped_by=dict(collections.Counter(r['stopped_by'] for r in dev_clean)),
            pilot_reference='v3 equation_cmp_example/L1 clean local accuracy 0.6534 (CI 0.568-0.741)')
    return out
