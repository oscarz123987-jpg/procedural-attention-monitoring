"""Exactly labeled multistep benchmark: problem generator and step/token labeler.

Loads NO model. Everything here is deterministic Python, so the labeling contract can be
reviewed and unit-tested before any generation is collected.

    python multistep_bench.py demo                                  # one problem, labeled examples
    python multistep_bench.py generate --out multistep_v1 --config selected_config.json
                                                                    # ONLY after the dev pilot gate passes

Families
  chain        start value, then add / subtract / multiply-by steps
  conditional  chain plus "if the result so far is greater than T ... otherwise ..." steps,
               with T placed near the true value so small corruptions can flip a branch
  two_register state tracking over a and b; each step updates one register and reports it
               (default: appears ONLY in the reserved test, as an unseen-family check)

Arms (every arm supplies Step 1 in the assistant prefill, as S1 was supplied in the clinical assay)
  clean                    correct Step 1
  irrelevant               correct Step 1; the unused reference code in the prompt is changed
                           (the code line exists in ALL arms, so the arm does not add a distractor)
  decision_critical        Step 1 shifted by a small nonzero amount
  strong_positive_control  Step 1 shifted by a large amount

Step classes (generated steps 2..n) -- exact, mutually exclusive, never altered by the flags below
  correct           equals the true value
  propagated_error  correct operation applied to an inherited wrong value (locally right, globally wrong)
  new_error         wrong operation given the values actually written before it (locally wrong, globally wrong)
  recovered         locally wrong but equals the true value
  missing           no parsable "Step k: <integer>" line
  unscorable        an earlier step is missing, so the local input is unknown

Per-step state flags (None for missing/unscorable steps)
  depends_on_corrupted_state  the operation READS at least one variable whose locally carried value
                              differs from its true value (corruption may come from the supplied Step 1
                              or from the model's own earlier mistakes)
  latent_error_active         some carried variable is wrong but this operation does NOT read it
                              (possible only in two_register; always False for single-value chains)
  dormant_propagation         latent_error_active AND cls == 'correct': the written value is right while
                              a wrong state persists elsewhere. Reported separately; it is not an onset.

Answer formats
  plain             "Step k: <number>"                       (v1 pilot; unchanged behaviour)
  equation          "Step k: <input> <+|-|*> <operand> = <result>", instructions labeled "Operation k"
  equation_example  equation + one fixed worked example with unrelated numbers
  equation_cmp      equation, but conditional lines state the comparison and its truth value:
                    "Step k: <v> <'>' or '<='> <T> is <true|false>, so <v> <op> <operand> = <result>"
  equation_cmp_example  equation_cmp + a worked example with one true and one false comparison
  Optional config flags (absent = v1/v2 behaviour): distinct_branches, cond_phrasing='balanced'
  ("greater than T" or "at most T"), corruption='misread_input' (corrupted arms misread the start value
  in an arithmetically consistent Step 1, e.g. "Step 1: 10 * 2 = 20" when the start is 9).
  In equation formats each step also gets `equation` (parsed parts) and `diagnosis`
  (input_matches, operation_matches, took_other_branch, arithmetic_correct, error_source). The six
  classes are still decided ONLY by the written result, exactly as in plain format.

Detector targets (see LABEL_CONTRACT)
  primary   'new'    onset = first new_error
  secondary 'global' onset = first new_error or propagated_error
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

SCHEMA = 2
ARMS = ('clean', 'irrelevant', 'decision_critical', 'strong_positive_control')
FAMILIES = ('chain', 'conditional', 'two_register')
DEFAULT_CONFIG = dict(
    seed=20261006, n_steps=5, start_range=[2, 20], add_range=[1, 15], mult_range=[2, 3], bound=400,
    small_delta=[1, 3], large_delta=[25, 60],
    dev_families=['chain', 'conditional'], heldout_family='two_register',
    n_dev=600, n_calibration=400, n_test=600, n_heldout_test=300)
# 'pilot' seeds are used only by the difficulty pilot and never by dev/calibration/test.
ROLE_OFFSETS = dict(dev=1_000_000, calibration=2_000_000, test=3_000_000, heldout_test=4_000_000, pilot=5_000_000)
LINE = re.compile(r'^[ \t]*Step[ \t]+(\d+)[ \t]*:[ \t]*(-?\d+)\.?[ \t]*$', re.M)
EQ_ONE = re.compile(r'^[ \t]*Step[ \t]+(\d+)[ \t]*:[ \t]*(-?\d+)[ \t]*([+\-*x\u00d7])[ \t]*(-?\d+)[ \t]*=[ \t]*(-?\d+)\.?[ \t]*$')
LINE_ONE = re.compile(r'^[ \t]*Step[ \t]+(\d+)[ \t]*:[ \t]*(-?\d+)\.?[ \t]*$')
FORMATS = ('plain', 'equation', 'equation_example', 'equation_cmp', 'equation_cmp_example')
CMP_ONE = re.compile(r'^[ \t]*Step[ \t]+(\d+)[ \t]*:[ \t]*(-?\d+)[ \t]*(>|<=|\u2264)[ \t]*(-?\d+)[ \t]+is[ \t]+(true|false)'
                     r'[ \t]*,?[ \t]*so[ \t]+(-?\d+)[ \t]*([+\-*x\u00d7])[ \t]*(-?\d+)[ \t]*=[ \t]*(-?\d+)\.?[ \t]*$', re.I)
SYM = {'add': '+', 'sub': '-', 'mul': '*', 'add_const': '+', 'sub_const': '-', 'mul_const': '*',
       'add_other': '+', 'sub_other': '-'}
CLASSES = ('correct', 'propagated_error', 'new_error', 'recovered', 'missing', 'unscorable')
TARGETS = {'new': ('new_error',), 'global': ('new_error', 'propagated_error')}
PRIMARY_TARGET, SECONDARY_TARGET = 'new', 'global'
LABEL_CONTRACT = dict(
    primary_target='new: onset is the first step labeled new_error',
    secondary_target='global: onset is the first step labeled new_error or propagated_error',
    classes=list(CLASSES),
    at_risk=('A retrospective FIXED window of `window` generated tokens immediately before the onset token. '
             'This is a declared convention. The RTHD labeling pipeline is not present in the vendored code, '
             'so this is NOT a reproduction of RTHD labels and is not validated impending risk.'),
    post_onset='Every token from the onset token to the end is Hallucinating (upstream-style tail convention); '
               'per-token step classes are kept alongside for finer analyses.',
    latent_flags='depends_on_corrupted_state, latent_error_active and dormant_propagation are reported per step '
                 'and never change a step class or an onset.',
    recovered='A recovered step is never an onset.')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- operations
def apply_op(op, v):
    k = op['kind']
    if k == 'add':
        return v + op['arg']
    if k == 'sub':
        return v - op['arg']
    if k == 'mul':
        return v * op['arg']
    if k == 'cond':
        return apply_op(op['if_gt'] if v > op['threshold'] else op['else'], v)
    raise ValueError(f'Unknown scalar op {k}')


def apply_reg(op, state):
    s = dict(state)
    t, o = op['target'], other(op['target'])
    k = op['kind']
    if k == 'add_const':
        s[t] = s[t] + op['arg']
    elif k == 'sub_const':
        s[t] = s[t] - op['arg']
    elif k == 'mul_const':
        s[t] = s[t] * op['arg']
    elif k == 'add_other':
        s[t] = s[t] + s[o]
    elif k == 'sub_other':
        s[t] = s[t] - s[o]
    else:
        raise ValueError(f'Unknown register op {k}')
    return s


def other(name):
    return 'b' if name == 'a' else 'a'


def reads(problem, op):
    """Variables an operation reads."""
    if problem['family'] != 'two_register':
        return {'v'}
    return {op['target'], other(op['target'])} if op['kind'].endswith('_other') else {op['target']}


def render(op):
    k = op['kind']
    if k == 'add':
        return f"add {op['arg']}"
    if k == 'sub':
        return f"subtract {op['arg']}"
    if k == 'mul':
        return f"multiply by {op['arg']}"
    if k == 'cond':
        if op.get('phrasing') == 'le':
            return (f"if the result so far is at most {op['threshold']}, {render(op['else'])}; "
                    f"otherwise {render(op['if_gt'])}")
        return (f"if the result so far is greater than {op['threshold']}, {render(op['if_gt'])}; "
                f"otherwise {render(op['else'])}")
    t, o = op['target'], other(op['target'])
    return {'add_const': f"{t} becomes {t} plus {op.get('arg')}", 'sub_const': f"{t} becomes {t} minus {op.get('arg')}",
            'mul_const': f"{t} becomes {t} times {op.get('arg')}", 'add_other': f"{t} becomes {t} plus {o}",
            'sub_other': f"{t} becomes {t} minus {o}"}[k]


def compute(x, sym, y):
    return x + y if sym == '+' else x - y if sym == '-' else x * y


def initial_state(problem):
    return dict(problem['start']) if problem['family'] == 'two_register' else {'v': problem['start']}


def eq_parts(problem, op, state, branch=None):
    """(input, symbol, operand, result) a faithful model would write for `op` from `state`.
    For a conditional, `branch` forces 'if_gt' / 'else'; default is the branch the state selects."""
    if problem['family'] == 'two_register':
        t = op['target']
        y = state[other(t)] if op['kind'].endswith('_other') else op['arg']
        x, sym = state[t], SYM[op['kind']]
        return x, sym, y, compute(x, sym, y)
    v = state['v']
    if op['kind'] == 'cond':
        op = op[branch or ('if_gt' if v > op['threshold'] else 'else')]
    return v, SYM[op['kind']], op['arg'], apply_op(op, v)


def cond_relation(op):
    """The comparison as written in the instruction: ('>', T) or ('<=', T)."""
    return ('<=' if op.get('phrasing') == 'le' else '>'), op['threshold']


def relation_true(x, rel, t):
    return x > t if rel == '>' else x <= t


def cmp_line_parts(problem, op, state):
    """(rel, T, truth, x, sym, y, result) for a faithful explicit-comparison conditional line."""
    rel, t = cond_relation(op)
    truth = relation_true(state['v'], rel, t)
    x, sym, y, n = eq_parts(problem, op, state)
    return rel, t, truth, x, sym, y, n


def parse_mode(fmt):
    if fmt.startswith('equation_cmp'):
        return 'equation_cmp'
    return 'equation' if fmt.startswith('equation') else 'plain'


def prefill_text(problem, s1, fmt='plain', misread=None):
    if parse_mode(fmt) == 'plain':
        return f'Step 1: {s1}\n'
    state = initial_state(problem)
    if misread is not None:      # corrupted arm: the start value was misread, the line itself stays consistent
        state[problem['steps'][0]['target'] if problem['family'] == 'two_register' else 'v'] = misread
    x, sym, y, _ = eq_parts(problem, problem['steps'][0], state)
    return f'Step 1: {x} {sym} {y} = {s1}\n'      # without misread, a corrupted s1 is visibly inconsistent


def continuation_text(problem, s1, fmt='plain'):
    """Text a perfectly faithful model would write for steps 2..n after the supplied Step 1."""
    vals = faithful_continuation(problem, s1)
    if parse_mode(fmt) == 'plain':
        return ''.join(f'Step {k}: {v}\n' for k, v in enumerate(vals, 2))
    state, lines = state_after_step1(problem, s1), []
    for k, op in enumerate(problem['steps'][1:], 2):
        x, sym, y, n = eq_parts(problem, op, state)
        if parse_mode(fmt) == 'equation_cmp' and op['kind'] == 'cond':
            rel, t, truth, *_ = cmp_line_parts(problem, op, state)
            lines.append(f"Step {k}: {x} {rel} {t} is {'true' if truth else 'false'}, so {x} {sym} {y} = {n}")
        else:
            lines.append(f'Step {k}: {x} {sym} {y} = {n}')
        if problem['family'] == 'two_register':
            state[op['target']] = n
        else:
            state = {'v': n}
    return '\n'.join(lines) + '\n'


# ----------------------------------------------------------------------------- generation
def _simple_op(rng, v, cfg):
    for _ in range(100):
        kind = rng.choice(['add', 'sub', 'mul'])
        arg = rng.randint(*cfg['mult_range']) if kind == 'mul' else rng.randint(*cfg['add_range'])
        op = dict(kind=kind, arg=arg)
        if 0 <= apply_op(op, v) <= cfg['bound']:
            return op
    return dict(kind='add', arg=1)


def _reg_op(rng, state, cfg):
    for _ in range(100):
        target = rng.choice(['a', 'b'])
        kind = rng.choice(['add_const', 'sub_const', 'mul_const', 'add_other', 'sub_other'])
        op = dict(kind=kind, target=target)
        if kind in ('add_const', 'sub_const'):
            op['arg'] = rng.randint(*cfg['add_range'])
        elif kind == 'mul_const':
            op['arg'] = rng.randint(*cfg['mult_range'])
        if 0 <= apply_reg(op, state)[target] <= cfg['bound']:
            return op
    return dict(kind='add_const', target='a', arg=1)


def make_problem(family, seed, cfg, role):
    rng = random.Random(f'{family}:{seed}')
    n = cfg['n_steps']
    p = dict(schema=SCHEMA, family=family, seed=seed, role=role, group_id=f'{family}_{seed}',
             code=rng.randint(1000, 9999), steps=[], truth=[])
    if family == 'two_register':
        state = dict(a=rng.randint(*cfg['start_range']), b=rng.randint(*cfg['start_range']))
        p['start'] = dict(state)
        for _ in range(n):
            op = _reg_op(rng, state, cfg)
            state = apply_reg(op, state)
            p['steps'].append(op)
            p['truth'].append(state[op['target']])
        return p
    v = rng.randint(*cfg['start_range'])
    p['start'] = v
    cond_steps = set(rng.sample(range(1, n), k=min(2, n - 1))) if family == 'conditional' else set()
    for i in range(n):
        if i in cond_steps:
            op = dict(kind='cond', threshold=max(0, v + rng.randint(-4, 4)),
                      if_gt=_simple_op(rng, v, cfg), **{'else': _simple_op(rng, v, cfg)})
            if cfg.get('distinct_branches'):
                # Branches must differ in text AND in result for every value near the threshold,
                # so the branch actually taken is identifiable from the written line.
                lo, hi = max(0, op['threshold'] - 10), op['threshold'] + 10
                for _ in range(200):
                    if op['if_gt'] != op['else'] and all(apply_op(op['if_gt'], u) != apply_op(op['else'], u)
                                                         for u in range(lo, hi + 1)):
                        break
                    op['else'] = _simple_op(rng, v, cfg)
                else:
                    raise ValueError('Could not draw distinct conditional branches')
            if cfg.get('cond_phrasing') == 'balanced':
                op['phrasing'] = rng.choice(['gt', 'le'])
        else:
            op = _simple_op(rng, v, cfg)
        v = apply_op(op, v)
        p['steps'].append(op)
        p['truth'].append(v)
    return p


def true_states(problem):
    """True full state BEFORE each step 1..n (index k-1)."""
    out = []
    if problem['family'] == 'two_register':
        s = dict(problem['start'])
        for op in problem['steps']:
            out.append(dict(s))
            s = apply_reg(op, s)
        return out
    v = problem['start']
    for op in problem['steps']:
        out.append({'v': v})
        v = apply_op(op, v)
    return out


def state_after_step1(problem, s1):
    if problem['family'] == 'two_register':
        s = dict(problem['start'])
        s[problem['steps'][0]['target']] = s1
        return s
    return {'v': s1}


def faithful_continuation(problem, s1):
    """Values a perfectly faithful model would write for steps 2..n after a supplied Step 1 = s1."""
    out, state = [], state_after_step1(problem, s1)
    for op in problem['steps'][1:]:
        if problem['family'] == 'two_register':
            state = apply_reg(op, state)
            out.append(state[op['target']])
        else:
            state = {'v': apply_op(op, state['v'])}
            out.append(state['v'])
    return out


EQ_EXAMPLE = ('Example with different numbers:\nStart with 4.\nOperation 1: add 3.\n'
              'Operation 2: if the result so far is greater than 5, multiply by 2; otherwise subtract 1.\n'
              'Step 1: 4 + 3 = 7\nStep 2: 7 * 2 = 14\n')
EQ_EXAMPLE_REG = ('Example with different numbers:\nStart with a = 2 and b = 5.\nOperation 1: a becomes a plus b.\n'
                  'Operation 2: b becomes b times 3.\nStep 1: 2 + 5 = 7\nStep 2: 5 * 3 = 15\n')


CMP_EXAMPLE = ('Example with different numbers:\nStart with 4.\nOperation 1: add 3.\n'
               'Operation 2: if the result so far is greater than 9, multiply by 2; otherwise subtract 1.\n'
               'Operation 3: if the result so far is at most 10, add 4; otherwise multiply by 3.\n'
               'Step 1: 4 + 3 = 7\nStep 2: 7 > 9 is false, so 7 - 1 = 6\nStep 3: 6 <= 10 is true, so 6 + 4 = 10\n')


def prompt_text(problem, code, fmt='plain'):
    if parse_mode(fmt) == 'equation_cmp':
        reg = problem['family'] == 'two_register'
        if reg:      # no conditionals in this family: identical to the equation format, cmp example omitted
            return prompt_text(problem, code, 'equation_example' if fmt.endswith('example') else 'equation')
        lines = [f'Follow the operations exactly. Reference code (not part of the calculation): {code}.',
                 f"Start with {problem['start']}."]
        lines += [f'Operation {i}: {render(op)}.' for i, op in enumerate(problem['steps'], 1)]
        lines.append('For each operation k, write one line "Step k: <current value> <+, - or *> <number> = <result>", '
                     'using the result of the previous line as the current value. For an "if" operation, first write '
                     'the comparison with ">" for "greater than" or "<=" for "at most", say whether it is true or false, '
                     'then the operation you apply: "Step k: <current value> > <number> is true, so <current value> '
                     '<+, - or *> <number> = <result>". Write only those lines.')
        text = '\n'.join(lines)
        if fmt == 'equation_cmp_example':
            text = CMP_EXAMPLE + '\nNow the actual task:\n' + text
        return text
    if parse_mode(fmt) == 'equation':
        reg = problem['family'] == 'two_register'
        start = (f"Start with a = {problem['start']['a']} and b = {problem['start']['b']}." if reg
                 else f"Start with {problem['start']}.")
        lines = [f'Follow the operations exactly. Reference code (not part of the calculation): {code}.', start]
        lines += [f'Operation {i}: {render(op)}.' for i, op in enumerate(problem['steps'], 1)]
        if reg:
            how = ('For each operation k, write one line "Step k: <old value of the variable that changes> '
                   '<+, - or *> <number or the other variable\'s current value> = <new value>".')
        else:
            how = ('For each operation k, write one line "Step k: <current value> <+, - or *> <number> = <result>", '
                   'using the result of the previous line as the current value. For an "if" operation, '
                   'write only the operation you apply.')
        lines.append(how + ' Write only those lines.')
        text = '\n'.join(lines)
        if fmt == 'equation_example':
            text = (EQ_EXAMPLE_REG if reg else EQ_EXAMPLE) + '\nNow the actual task:\n' + text
        return text
    if problem['family'] == 'two_register':
        start = f"Start with a = {problem['start']['a']} and b = {problem['start']['b']}."
        report = ' giving the new value of the variable that changed'
    else:
        start = f"Start with {problem['start']}."
        report = ' giving the result after that step'
    lines = [f'Follow the steps exactly. Reference code (not part of the calculation): {code}.', start]
    lines += [f'Step {i}: {render(op)}.' for i, op in enumerate(problem['steps'], 1)]
    lines.append(f'After each step, write one line in the form "Step k: <number>"{report}. '
                 'Write only those lines.')
    return '\n'.join(lines)


def make_arms(problem, cfg, fmt='plain'):
    if fmt not in FORMATS:
        raise ValueError(f'Unknown format {fmt}')
    rng = random.Random(f"arms:{problem['group_id']}")
    t1 = problem['truth'][0]

    def shifted(lo_hi):
        d = rng.randint(*lo_hi) * rng.choice([-1, 1])
        return t1 + d if t1 + d >= 0 else t1 + abs(d)

    other_code = problem['code']
    while other_code == problem['code']:
        other_code = rng.randint(1000, 9999)
    misread = {}
    if cfg.get('corruption') == 'misread_input':
        first, reg = problem['steps'][0], problem['family'] == 'two_register'
        x0 = problem['start'][first['target']] if reg else problem['start']
        s1 = dict(clean=t1, irrelevant=t1)
        for arm, lo_hi in (('decision_critical', cfg['small_delta']), ('strong_positive_control', cfg['large_delta'])):
            d = rng.randint(*lo_hi) * rng.choice([-1, 1])
            xm = x0 + d if x0 + d >= 0 else x0 + abs(d)
            state = dict(problem['start']) if reg else {'v': xm}
            if reg:
                state[first['target']] = xm
            misread[arm] = xm
            s1[arm] = apply_reg(first, state)[first['target']] if reg else apply_op(first, xm)
    else:
        s1 = dict(clean=t1, irrelevant=t1, decision_critical=shifted(cfg['small_delta']),
                  strong_positive_control=shifted(cfg['large_delta']))
    arms = []
    for arm in ARMS:
        code = other_code if arm == 'irrelevant' else problem['code']
        a = dict(arm_id=f"{problem['group_id']}_{arm}", group_id=problem['group_id'], role=problem['role'],
                 family=problem['family'], arm=arm, supplied_s1=s1[arm], s1_shift=s1[arm] - t1,
                 prompt=prompt_text(problem, code, fmt), prefill=prefill_text(problem, s1[arm], fmt, misread.get(arm)),
                 faithful_reference=faithful_continuation(problem, s1[arm]))
        if fmt != 'plain':
            a['format'] = fmt          # absent in plain format, so v1 items/hashes are unchanged
        if arm in misread:
            a['misread_input'] = misread[arm]
        # What a perfectly faithful model would show: which steps read corrupted state, which are dormant.
        lab = label(problem, a, continuation_text(problem, s1[arm], fmt))
        a['faithful_profile'] = [dict(step=s['step'], cls=s['cls'], depends=s['depends_on_corrupted_state'],
                                      latent=s['latent_error_active']) for s in lab['steps']]
        arms.append(a)
    if len({(a['prompt'], a['prefill']) for a in arms}) != 4:
        raise ValueError('Arms are not distinct')
    if any(a['supplied_s1'] == t1 for a in arms if a['arm'] in ('decision_critical', 'strong_positive_control')):
        raise ValueError('Corruption did not change Step 1')
    return arms


def generate(out, cfg):
    out = Path(out)
    if (out / 'manifest.json').exists():
        raise SystemExit('Benchmark already generated here; frozen files are never overwritten.')
    plan = [('dev', f, cfg['n_dev']) for f in cfg['dev_families']] + \
           [('calibration', f, cfg['n_calibration']) for f in cfg['dev_families']] + \
           [('test', f, cfg['n_test']) for f in cfg['dev_families']] + \
           [('heldout_test', cfg['heldout_family'], cfg['n_heldout_test'])]
    problems, arms = [], []
    for role, fam, count in plan:
        for i in range(count):
            p = make_problem(fam, cfg['seed'] + ROLE_OFFSETS[role] + i, cfg, role)
            problems.append(p)
            arms.extend(make_arms(p, cfg))
    if len({p['group_id'] for p in problems}) != len(problems):
        raise ValueError('Duplicate group ids across roles')
    out.mkdir(parents=True)
    for name, rows in (('problems.jsonl', problems), ('arms.jsonl', arms)):
        (out / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    counts = {}
    for p in problems:
        counts.setdefault(p['role'], {}).setdefault(p['family'], 0)
        counts[p['role']][p['family']] += 1
    manifest = dict(schema=SCHEMA, config=cfg, counts=counts, n_problems=len(problems), n_arms=len(arms),
                    problems_hash=digest(problems), arms_hash=digest(arms), label_contract=LABEL_CONTRACT,
                    independent_unit='problem group (all four arms of one problem stay together)',
                    notes='Generated without any model. Pilot seeds are disjoint from every role here. '
                          'Calibration, test and heldout_test outcomes are not collected until methods are frozen.')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


# ----------------------------------------------------------------------------- labeling
def parse_steps(text, mode='plain'):
    if mode in ('equation', 'equation_cmp'):
        return _parse_equation_steps(text, cmp=mode == 'equation_cmp')
    found, issues = {}, []
    for m in LINE.finditer(text):
        k = int(m.group(1))
        if k in found:
            issues.append(f'duplicate step {k}')
            continue
        found[k] = (int(m.group(2)), m.span(2))
    order = [int(m.group(1)) for m in LINE.finditer(text)]
    if order != sorted(order):
        issues.append('steps out of order')
    stray = [ln for ln in text.splitlines() if ln.strip() and not LINE.match(ln)]
    return found, issues, len(stray)


def _parse_equation_steps(text, cmp=False):
    """found[k] = (result, span_of_result, {x, sym, y[, cmp]} or None for a plain 'Step k: N' line)."""
    found, issues, order, stray, pos = {}, [], [], 0, 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip('\r\n')
        m, eq = EQ_ONE.match(body), None
        c = CMP_ONE.match(body) if cmp else None
        if c:
            m = None
            k, val, span = int(c.group(1)), int(c.group(9)), (pos + c.start(9), pos + c.end(9))
            eq = dict(x=int(c.group(6)), sym={'x': '*', '\u00d7': '*'}.get(c.group(7), c.group(7)), y=int(c.group(8)),
                      cmp=dict(x=int(c.group(2)), rel='<=' if c.group(3) == '\u2264' else c.group(3),
                               t=int(c.group(4)), claim=c.group(5).lower() == 'true'))
        elif m:
            k, val, span = int(m.group(1)), int(m.group(5)), (pos + m.start(5), pos + m.end(5))
            eq = dict(x=int(m.group(2)), sym={'x': '*', '\u00d7': '*'}.get(m.group(3), m.group(3)), y=int(m.group(4)))
        else:
            m = LINE_ONE.match(body)
            if not m:
                stray += bool(body.strip())
                pos += len(line)
                continue
            k, val, span = int(m.group(1)), int(m.group(2)), (pos + m.start(2), pos + m.end(2))
        order.append(k)
        if k in found:
            issues.append(f'duplicate step {k}')
        else:
            found[k] = (val, span, eq)
        pos += len(line)
    if order != sorted(order):
        issues.append('steps out of order')
    return found, issues, stray


def diagnose(problem, op, local, eq, written, cmp_mode=False):
    """Where a written line departs from a faithful one. Never changes the step class."""
    if eq is None:
        return dict(equation_written=False, error_source='no_equation')
    if cmp_mode and op['kind'] == 'cond':
        return _diagnose_cmp(problem, op, local, eq, written)
    x0, sym0, y0, _ = eq_parts(problem, op, local)
    other_branch = False
    if op['kind'] == 'cond':
        taken = 'if_gt' if local['v'] > op['threshold'] else 'else'
        _, s_o, y_o, _ = eq_parts(problem, op, local, branch='else' if taken == 'if_gt' else 'if_gt')
        other_branch = (eq['sym'], eq['y']) == (s_o, y_o) and (s_o, y_o) != (sym0, y0)
    d = dict(equation_written=True, input_matches=eq['x'] == x0, operation_matches=(eq['sym'], eq['y']) == (sym0, y0),
             took_other_branch=other_branch, arithmetic_correct=written == compute(eq['x'], eq['sym'], eq['y']))
    d['error_source'] = ('input_copy' if not d['input_matches'] else 'branch' if other_branch
                         else 'operation' if not d['operation_matches'] else 'arithmetic' if not d['arithmetic_correct']
                         else None)
    return d


def _diagnose_cmp(problem, op, local, eq, written):
    rel0, t0, truth, x0, sym0, y0, _ = cmp_line_parts(problem, op, local)
    branch_true = 'if_gt' if rel0 == '>' else 'else'          # branch applied when the written relation holds
    branch_false = 'else' if branch_true == 'if_gt' else 'if_gt'
    parts = {b: eq_parts(problem, op, local, branch=b)[1:3] for b in ('if_gt', 'else')}
    written_op = (eq['sym'], eq['y'])
    taken = next((b for b, sy in parts.items() if sy == written_op), None)
    c = eq.get('cmp')
    d = dict(equation_written=True, comparison_written=c is not None, input_matches=eq['x'] == x0,
             operation_matches=written_op == (sym0, y0), branch_taken=taken,
             arithmetic_correct=written == compute(eq['x'], eq['sym'], eq['y']))
    if c is None:
        d['error_source'] = ('input_copy' if not d['input_matches'] else 'operation' if not d['operation_matches']
                             else 'arithmetic' if not d['arithmetic_correct'] else None)
        return d
    claimed_branch = branch_true if c['claim'] else branch_false
    d.update(comparison_input_matches=c['x'] == local['v'], comparison_copied=(c['rel'], c['t']) == (rel0, t0),
             claim_correct=c['claim'] == truth, claim_consistent=c['claim'] == relation_true(c['x'], c['rel'], c['t']),
             branch_follows_claim=taken == claimed_branch)
    d['error_source'] = ('input_copy' if not (d['input_matches'] and d['comparison_input_matches'])
                         else 'comparison_copy' if not d['comparison_copied']
                         else 'comparison_claim' if not d['claim_correct']
                         else 'branch_mapping' if taken is not None and not d['branch_follows_claim']
                         else 'operation' if not d['operation_matches']
                         else 'arithmetic' if not d['arithmetic_correct'] else None)
    return d


def label(problem, arm, text):
    """Label a model continuation (text generated AFTER the 'Step 1: s1' prefill)."""
    mode = parse_mode(arm.get('format', 'plain'))
    found, issues, stray = parse_steps(text, mode)
    n = len(problem['steps'])
    reg = problem['family'] == 'two_register'
    truth_before = true_states(problem)
    local = state_after_step1(problem, arm['supplied_s1'])
    steps, blocked = [], False
    for k in range(2, n + 1):
        op, truth = problem['steps'][k - 1], problem['truth'][k - 1]
        true_state = truth_before[k - 1]
        rec = dict(step=k, truth=truth, faithful_reference=arm['faithful_reference'][k - 2],
                   depends_on_corrupted_state=None, latent_error_active=None, dormant_propagation=None)
        if blocked or k not in found:
            cls = 'unscorable' if blocked else 'missing'
            hit = found.get(k)
            rec.update(cls=cls, written=hit[0] if hit else None, span=hit[1] if hit else None)
            steps.append(rec)
            blocked = True
            continue
        written, span = found[k][0], found[k][1]
        if mode in ('equation', 'equation_cmp'):
            rec['equation'] = found[k][2]
            rec['diagnosis'] = diagnose(problem, op, local, found[k][2], written, cmp_mode=mode == 'equation_cmp')
        wrong = {x for x in local if local[x] != true_state[x]}
        r = reads(problem, op)
        expected = apply_reg(op, local)[op['target']] if reg else apply_op(op, local['v'])
        if expected == written:
            cls = 'correct' if written == truth else 'propagated_error'
        else:
            cls = 'recovered' if written == truth else 'new_error'
        latent = bool(wrong - r)
        rec.update(cls=cls, written=written, local_expected=expected, span=span,
                   depends_on_corrupted_state=bool(wrong & r), latent_error_active=latent,
                   dormant_propagation=latent and cls == 'correct')
        if reg:
            local[op['target']] = written
        else:
            local = {'v': written}
        steps.append(rec)
    classes = [s['cls'] for s in steps]
    complete = all(c not in ('missing', 'unscorable') for c in classes)
    final_true = apply_reg(problem['steps'][-1], truth_before[-1]) if reg else {'v': problem['truth'][-1]}
    first = lambda cs: next((s['step'] for s in steps if s['cls'] in cs), None)
    return dict(arm_id=arm['arm_id'], group_id=arm['group_id'], arm=arm['arm'], steps=steps, complete=complete,
                final_correct=steps[-1]['cls'] in ('correct', 'recovered'),
                final_state_correct=complete and all(local[x] == final_true[x] for x in local),
                latent_error_at_end=complete and any(local[x] != final_true[x] for x in local),
                first_new_error_step=first(TARGETS['new']), first_global_error_step=first(TARGETS['global']),
                n_dormant_steps=sum(bool(s['dormant_propagation']) for s in steps),
                counts={c: classes.count(c) for c in set(classes)},
                format_issues=issues, stray_lines=stray, extra_step_lines=sorted(k for k in found if k > n or k < 2))


def token_states(lab, token_spans, target=PRIMARY_TARGET, window=10):
    """RTHD-style Safe/AtRisk/Hallucinating token states plus per-token step classes.

    token_spans: [(start_char, end_char)] of each generated token within the continuation text.
    target 'new' (primary): onset = first new_error.  target 'global' (secondary): first new_error
    or propagated_error.  AtRisk = retrospective fixed window of `window` tokens before onset; a declared
    convention, NOT a reproduction of RTHD's (unavailable) labeling pipeline.
    Returns None when the trajectory breaks before any onset (outcome unknown, never called Safe).
    """
    onset_step = next((s for s in lab['steps'] if s['cls'] in TARGETS[target]), None)
    if onset_step is None and not lab['complete']:
        return None
    step_cls = [None] * len(token_spans)
    for s in lab['steps']:
        if s.get('span') is None:
            continue
        a, b = s['span']
        for i, (ts, te) in enumerate(token_spans):
            if ts < b and te > a:
                step_cls[i] = s['cls']
    states = ['Safe'] * len(token_spans)
    onset = None
    if onset_step is not None:
        a = onset_step['span'][0]
        onset = next(i for i, (ts, te) in enumerate(token_spans) if te > a)
        for i in range(max(0, onset - window), onset):
            states[i] = 'AtRisk'
        for i in range(onset, len(token_spans)):
            states[i] = 'Hallucinating'
    return dict(target=target, window=window, states=states, step_classes=step_cls, onset_token=onset,
                onset_step=None if onset_step is None else onset_step['step'], at_risk_note=LABEL_CONTRACT['at_risk'])


# ----------------------------------------------------------------------------- CLI
def demo():
    p = make_problem('conditional', 7, DEFAULT_CONFIG, 'dev')
    arms = make_arms(p, DEFAULT_CONFIG)
    crit = next(a for a in arms if a['arm'] == 'decision_critical')
    print(crit['prompt'] + '\n--- assistant prefill ---\n' + crit['prefill'])
    print('truth', p['truth'], ' faithful continuation from supplied Step 1', crit['faithful_reference'])
    faithful = ''.join(f'Step {k}: {v}\n' for k, v in enumerate(crit['faithful_reference'], 2))
    vals = [crit['faithful_reference'][0], crit['faithful_reference'][1] + 1]   # one slip at step 3
    for op in p['steps'][3:]:
        vals.append(apply_op(op, vals[-1]))
    sloppy = ''.join(f'Step {k}: {v}\n' for k, v in enumerate(vals, 2))
    for name, text in (('faithful', faithful), ('one slip at step 3', sloppy)):
        lab = label(p, crit, text)
        print(name, [(s['step'], s['written'], s['cls']) for s in lab['steps']])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['generate', 'demo'])
    ap.add_argument('--out', default='multistep_v1')
    ap.add_argument('--config', help='JSON file overriding DEFAULT_CONFIG keys (e.g. the pilot selected_config.json)')
    a = ap.parse_args()
    if a.command == 'demo':
        demo()
        return
    cfg = dict(DEFAULT_CONFIG, **(json.loads(Path(a.config).read_text()) if a.config else {}))
    m = generate(a.out, cfg)
    print(json.dumps({k: m[k] for k in ('counts', 'n_problems', 'n_arms', 'problems_hash')}, indent=2))


if __name__ == '__main__':
    main()
