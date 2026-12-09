"""Gate 1 on DEVELOPMENT data: does an RTHD-style hidden-state probe beat cheap and conventional baselines
at a genuinely prospective point?

    python gate1.py                 # requires all clean dev trajectories; never touches sealed roles
    python gate1.py --allow-partial # smoke test only (never a pass, written to gate1_partial/)

ADOPTION (not a claim of earlier preregistration): this protocol is adopted when gate1.py is first run on
real data. Each run appends the UTC time and the sha256 of this file to gate1/adoption_log.jsonl BEFORE
any model is fitted, and the report records the hash it ran with. Before adoption, aggregate development
accuracy had been visible through collection status; no step-level detector analysis had been run.

PROTOCOL
  target        'new' (spontaneous new_error), clean arm. The global target with corrupted arms belongs to Gate 2.
  unit          one row per scored generated step; the problem (group_id) is the independent unit.
  eval set      steps up to and including each trajectory's FIRST new_error (later steps excluded, because
                RTHD-style labels mark every token after onset 'Hallucinating').
  PRIMARY timing  line_start = predictor state of the first token of the step's line: nothing of the line,
                including any comparison claim, has been generated. Gating uses ONLY this timing.
  secondary     pre_op (operator about to be written; a conditional's comparison claim and copied values are
                already visible). Reported with an extra visible-prefix baseline, as prediction of the upcoming
                operation only; never used for gating. pre_result / post_result: recognition, exploratory.
  primary probe RTHD-style 3-state MLP (vendored upstream MLP if importable) on layer 12, input
                [state_t, causal mean of states t-7..t] ("history-8 pooling"; RTHD-style, not a verified
                reproduction of upstream pooling); step score = 1 - P(Safe) at the timing token.
                Token labels are LINE-ANCHORED: for the first new_error, AtRisk = every token from the first
                token of that step's line up to the result onset; Hallucinating from onset on; Safe before.
                Reason (decided before any real-data fit): a fixed 10-token window usually ends inside the
                error's own line, so line-start tokens would be labelled Safe and a probe trained on them
                could not, by construction, warn at line start. The fixed-window variant (token_states
                window 10, the benchmark's declared convention) is reported for layer 12 as 'rthd10'.
  comparators   cheap: difficulty prior (observable-only and full-truth) x (logistic, gradient boosting);
                confidence (logistic; raw -margin); prior_full + confidence (logistic).
                conventional hidden-state: linear probe (logistic, C=0.01) on layer 12 at the same timing.
                BEST comparator = highest pooled pAUROC among ALL of these on the same rows.
  metric        pAUROC at FPR <= 0.10 (McClish-standardized), seed-ensemble of out-of-fold scores.
                Also reported: AUROC, AUPRC (with prevalence), sensitivity at FPR 0.05/0.10/0.20 using
                thresholds set on the same out-of-fold scores (descriptive, not calibrated).
  folds         5-fold grouped CV over ALL clean trajectories (every problem gets a fold), 3 seeds;
                scaling, class weights, early stopping and model fitting on training folds only.
  GATE 1 PASS   primary - best comparator pAUROC > 0 in EVERY seed AND paired problem-bootstrap 95% CI
                lower bound > 0. Also reported: whether ANY hidden-state method beats the best cheap baseline.
Writes <run>/gate1/report.json and oof_scores.npz.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bench_data as bd
import multistep_bench as mb

HERE = Path(__file__).resolve().parent
POSITIONS = ('line_start', 'pre_op', 'pre_result', 'post_result')
PRIMARY = dict(layer=12, position='line_start', target='new', arm='clean', eval_set='to_first_onset')
SECONDARY_POSITION = 'pre_op'
SEEDS = (7, 42, 137)
N_FOLDS = 5
MAX_FPR = 0.10
SENS_FPRS = (0.05, 0.10, 0.20)
HISTORY = 8
MLP_CFG = dict(max_steps=3000, eval_every=50, patience=10, lr=1e-3, weight_decay=.01, batch=256, inner_val=.2)
LINEAR_C = 0.01
EQ_TAIL = re.compile(r'(-?\d+)[ \t]*([+\-*x×])[ \t]*(-?\d+)[ \t]*=[ \t]*(-?\d+)\.?[ \t]*$')
STEP_HEAD = re.compile(r'^[ \t]*Step[ \t]+(\d+)[ \t]*:')
CMP_EXAMPLE_OPS = {('+', 3), ('*', 2), ('-', 1), ('+', 4), ('*', 3)}
CMP_EXAMPLE_NUMBERS = {int(x) for x in re.findall(r'\d+', mb.CMP_EXAMPLE)}
CHEAP = ('prior_obs_lr', 'prior_obs_hgb', 'prior_full_lr', 'prior_full_hgb', 'confidence_lr', 'confidence_neg_margin',
         'prior_full_plus_conf_lr')
PRIOR_OBS_NAMES = ['is_cond', 'family_conditional', 'step', 'is_last_step', 'sym_add', 'sym_sub', 'sym_mul', 'operand',
                   'log_obs_value', 'phrasing_le', 'cmp_true_obs', 'abs_margin_obs', 'example_op_match',
                   'example_number_match', 'has_next', 'prev_full_match', 'prev_sym_match', 'prev_operand_match',
                   'next_full_match', 'next_sym_match', 'next_operand_match', 'other_sym_match', 'other_operand_match',
                   'other_matches_prev', 'other_matches_next', 'other_sym_in_neighbors', 'other_operand_in_neighbors']
PRIOR_FULL_EXTRA = ['log_true_value', 'cmp_true_true', 'abs_margin_true', 'obs_differs_from_true']
PREFIX_NAMES = ['cmp_written', 'claim', 'claim_consistent_written', 'cmp_copied', 'cmp_input_matches_obs',
                'x_matches_obs', 'claim_matches_obs_truth']


# ----------------------------------------------------------------------------- step table
def line_starts(text):
    out, pos = {}, 0
    for line in text.splitlines(keepends=True):
        m = STEP_HEAD.match(line)
        if m and int(m.group(1)) not in out:
            out[int(m.group(1))] = (pos, line.rstrip('\r\n'))
        pos += len(line)
    return out


def tok_at(spans, c):
    for i, (a, b) in enumerate(spans):
        if b > c:
            return i
    return None


def step_ops(op):
    if op['kind'] == 'cond':
        return [(mb.SYM[op['if_gt']['kind']], op['if_gt']['arg']), (mb.SYM[op['else']['kind']], op['else']['arg'])]
    return [(mb.SYM[op['kind']], op['arg'])]


def prior_features(problem, k, v_obs, v_true):
    """Prospective prompt + observable-history features for step k (difficulty prior, binding controls)."""
    op = problem['steps'][k - 1]
    cond = op['kind'] == 'cond'
    _, sym, y, _ = mb.eq_parts(problem, op, {'v': v_obs})
    instructed = (sym, y)
    other = [o for o in step_ops(op) if o != instructed]
    prev_ops = step_ops(problem['steps'][k - 2]) if k >= 2 else []
    next_ops = step_ops(problem['steps'][k]) if k < len(problem['steps']) else []
    neigh = prev_ops + next_ops
    rel, t = mb.cond_relation(op) if cond else ('>', 0)
    obs = [float(cond), float(problem['family'] == 'conditional'), float(k), float(k == len(problem['steps'])),
           float(sym == '+'), float(sym == '-'), float(sym == '*'), float(y), float(np.log1p(abs(v_obs))),
           float(cond and rel == '<='), float(cond and mb.relation_true(v_obs, rel, t)),
           float(abs(v_obs - t)) if cond else 0.0,
           float(instructed in CMP_EXAMPLE_OPS), float(y in CMP_EXAMPLE_NUMBERS), float(bool(next_ops)),
           float(instructed in prev_ops), float(any(o[0] == sym for o in prev_ops)), float(any(o[1] == y for o in prev_ops)),
           float(instructed in next_ops), float(any(o[0] == sym for o in next_ops)), float(any(o[1] == y for o in next_ops)),
           float(any(o[0] == sym for o in other)), float(any(o[1] == y for o in other)),
           float(any(o in prev_ops for o in other)), float(any(o in next_ops for o in other)),
           float(any(o[0] == n[0] for o in other for n in neigh)), float(any(o[1] == n[1] for o in other for n in neigh))]
    full = obs + [float(np.log1p(abs(v_true))), float(cond and mb.relation_true(v_true, rel, t)),
                  float(abs(v_true - t)) if cond else 0.0, float(v_obs != v_true)]
    return obs, full


def prefix_features(problem, k, v_obs, eq):
    """Text visible BEFORE the operator token: comparison (claim, copied relation/threshold/input) and the
    equation input x. Never uses the operator, operand or result."""
    op = problem['steps'][k - 1]
    c = (eq or {}).get('cmp')
    x = (eq or {}).get('x')
    if op['kind'] != 'cond' or c is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0, float(x == v_obs) if x is not None else 0.0, 0.0]
    rel, t = mb.cond_relation(op)
    return [1.0, float(c['claim']), float(c['claim'] == mb.relation_true(c['x'], c['rel'], c['t'])),
            float((c['rel'], c['t']) == (rel, t)), float(c['x'] == v_obs), float(x == v_obs),
            float(c['claim'] == mb.relation_true(v_obs, rel, t))]


def conf_features(stats, w, p):
    pm, en, mg = stats['p_max'], stats['entropy'], stats['margin']
    pre = slice(w, p)
    has = p > w
    return [float(pm[p]), float(en[p]), float(mg[p]), float(pm[pre].min()) if has else 1.0,
            float(en[pre].max()) if has else 0.0, float(mg[pre].min()) if has else 1.0]


def step_table(recs):
    """One row per scored generated step, with timing positions and all comparator features."""
    rows = []
    for r in recs:
        prob, arm, lab, text, spans = r['problem'], r['arm'], r['label'], r['text'], r['token_spans']
        if spans is None:
            continue
        stats = {k: r['hidden'][k] for k in bd.STATS}
        lines = line_starts(text)
        truth_before = mb.true_states(prob)
        v_obs = mb.state_after_step1(prob, arm['supplied_s1'])['v']
        seen_onset, prev_ls = False, 0
        for s in lab['steps']:
            if s['cls'] in ('missing', 'unscorable'):
                break
            k = s['step']
            obs, full = prior_features(prob, k, v_obs, truth_before[k - 1]['v'])
            pos = dict.fromkeys(POSITIONS)
            if k in lines:
                start, body = lines[k]
                pos['line_start'] = tok_at(spans, start)
                m = EQ_TAIL.search(body)
                if m:
                    pos['pre_op'] = tok_at(spans, start + m.start(2))
                a, b = s['span']
                pos['pre_result'] = tok_at(spans, a)
                pos['post_result'] = next((i for i, (x0, x1) in enumerate(spans) if x0 >= b and x1 > x0), None)
            ls = pos['line_start']
            conf = {}
            for p in POSITIONS:
                if pos[p] is None or ls is None or pos[p] < ls:
                    conf[p] = None
                else:
                    conf[p] = conf_features(stats, prev_ls if p == 'line_start' else ls, pos[p])
            rows.append(dict(key=r['key'], group=arm['group_id'], family=prob['family'], step=k, cls=s['cls'],
                             y_new=int(s['cls'] == 'new_error'), cond=prob['steps'][k - 1]['kind'] == 'cond',
                             in_primary=not seen_onset, pos=pos, prior_obs=obs, prior_full=full,
                             prefix=prefix_features(prob, k, v_obs, s.get('equation')), conf=conf))
            seen_onset = seen_onset or s['cls'] == 'new_error'
            prev_ls = ls if ls is not None else prev_ls
            v_obs = s['written']
    return rows


# ----------------------------------------------------------------------------- folds / metrics
def group_folds(groups, seed, k=N_FOLDS):
    """{group: fold} over the given groups (all trajectories, not only rows that are evaluated)."""
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return {g: i % k for i, g in enumerate(uniq)}


def pauc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s, max_fpr=MAX_FPR)) if 0 < y.sum() < len(y) else None


def full_metrics(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if not 0 < y.sum() < len(y):
        return dict(n=int(len(y)), positives=int(y.sum()))
    neg = s[y == 0]
    sens = {}
    for f in SENS_FPRS:
        thr = np.quantile(neg, 1 - f)
        sens[f'sens_at_fpr_{f:.2f}'] = round(float((s[y == 1] > thr).mean()), 4)
        sens[f'achieved_fpr_{f:.2f}'] = round(float((neg > thr).mean()), 4)
    return dict(n=int(len(y)), positives=int(y.sum()), prevalence=round(float(y.mean()), 4),
                pauc=round(pauc(y, s), 4), auroc=round(float(roc_auc_score(y, s)), 4),
                auprc=round(float(average_precision_score(y, s)), 4), **sens)


def paired_boot(y, a, b, g, n=2000, seed=0):
    y, a, b, g = map(np.asarray, (y, a, b, g))
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in uniq}
    d = []
    for _ in range(n):
        ix = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        if 0 < y[ix].sum() < len(ix):
            d.append(roc_auc_score(y[ix], a[ix], max_fpr=MAX_FPR) - roc_auc_score(y[ix], b[ix], max_fpr=MAX_FPR))
    return [round(float(np.quantile(d, q)), 4) for q in (.025, .975)] if d else None


# ----------------------------------------------------------------------------- RTHD-style probe
def mlp_factory():
    try:
        sys.path.insert(0, str(HERE.parent))
        from bridge import upstream
        cls = upstream().MLP
        return (lambda d: cls(hidden_dim=d, num_classes=3)), 'vendored RTHD MLP (hidden->64->ReLU->3)'
    except Exception:
        import torch.nn as nn
        return (lambda d: nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 3))), \
            'local reimplementation hidden->64->ReLU->3 (vendored MLP not importable)'


def pooled_features(states_l):
    """[T, d] -> [T, 2d] = [state_t, causal mean of states max(0,t-7)..t] (reset at generation start)."""
    cs = np.cumsum(states_l, 0, dtype=np.float64)
    T = len(states_l)
    out = np.empty((T, 2 * states_l.shape[1]), np.float32)
    for t in range(T):
        a = max(0, t - HISTORY + 1)
        out[t] = np.concatenate([states_l[t], (cs[t] - (cs[a - 1] if a > 0 else 0)) / (t - a + 1)])
    return out


STATE_ID = {'Safe': 0, 'AtRisk': 1, 'Hallucinating': 2}


def train_mlp(make, xtr, ytr, xva, yva, seed):
    import torch
    torch.manual_seed(seed)
    model = make(xtr.shape[1])
    counts = np.bincount(ytr, minlength=3).astype(float)
    w = np.where(counts > 0, 1 / np.maximum(counts, 1), 0)
    w = w / w.sum()
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=MLP_CFG['lr'], weight_decay=MLP_CFG['weight_decay'])
    tx, ty = torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.int64))
    vx, vy = torch.from_numpy(xva), torch.from_numpy(yva.astype(np.int64))
    gen = torch.Generator().manual_seed(seed)

    def val_loss():
        model.eval()
        with torch.no_grad():
            return float(lossf(model(vx), vy))

    best, best_step, bad, step = val_loss(), 0, 0, 0
    state = {k: v.clone() for k, v in model.state_dict().items()}
    curve = [(0, round(best, 4))]
    while step < MLP_CFG['max_steps'] and bad < MLP_CFG['patience']:
        for ix in torch.randperm(len(ty), generator=gen).split(MLP_CFG['batch']):
            model.train()
            opt.zero_grad()
            lossf(model(tx[ix]), ty[ix]).backward()
            opt.step()
            step += 1
            if step % MLP_CFG['eval_every'] == 0:
                vl = val_loss()
                curve.append((step, round(vl, 4)))
                if vl < best - 1e-4:
                    best, best_step, bad = vl, step, 0
                    state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
            if step >= MLP_CFG['max_steps'] or bad >= MLP_CFG['patience']:
                break
    model.load_state_dict(state)
    model.eval()
    return model, dict(best_step=best_step, stopped=step, best_val=round(best, 4), curve=curve)


def token_labels(r, mode):
    """Token states for target 'new'. mode 'line': AtRisk from the onset step's line start to the onset;
    mode 'fixed10': the benchmark's token_states (10-token window). None = trajectory unusable (broken
    before any onset)."""
    if mode == 'fixed10':
        ts = (r['token_states'] or {}).get('new')
        return None if ts is None else np.array([STATE_ID[s] for s in ts['states']], np.int64)
    lab, spans = r['label'], r['token_spans']
    onset_step = next((s for s in lab['steps'] if s['cls'] == 'new_error'), None)
    if onset_step is None and not lab['complete']:
        return None
    y = np.zeros(len(spans), np.int64)
    if onset_step is not None:
        onset = tok_at(spans, onset_step['span'][0])
        line = line_starts(r['text']).get(onset_step['step'])
        start = tok_at(spans, line[0]) if line else onset
        start = onset if start is None or start > onset else start
        y[start:onset] = STATE_ID['AtRisk']
        y[onset:] = STATE_ID['Hallucinating']
    return y


def rthd_scores(recs, rows, layer_idx, seed, fold_of, make, mode='line'):
    """Out-of-fold step scores at every position for one layer and seed. Returns {position: array}."""
    import torch
    feats, labels, groups = [], [], []
    by_key = {}
    for r in recs:
        if r['token_spans'] is None:
            continue
        f = pooled_features(r['hidden']['states'][:, layer_idx].astype(np.float32))
        by_key[r['key']] = f
        yl = token_labels(r, mode)
        if yl is None:
            continue
        feats.append(f)
        labels.append(yl)
        groups.append(np.full(len(f), r['arm']['group_id'], object))
    X, Y, G = np.concatenate(feats), np.concatenate(labels), np.concatenate(groups)
    tok_fold = np.array([fold_of[g] for g in G])
    out = {p: np.full(len(rows), np.nan) for p in POSITIONS}
    logs = []
    rng = np.random.default_rng(seed)
    for f in range(N_FOLDS):
        tr = np.flatnonzero(tok_fold != f)
        tr_groups = np.array(sorted(set(G[tr])))
        rng.shuffle(tr_groups)
        val_groups = set(tr_groups[:max(1, int(len(tr_groups) * MLP_CFG['inner_val']))])
        is_val = np.array([gg in val_groups for gg in G[tr]])
        fit, val = tr[~is_val], tr[is_val]
        mu, sd = X[fit].mean(0), np.maximum(X[fit].std(0), 1e-4)
        model, log = train_mlp(make, ((X[fit] - mu) / sd).astype(np.float32), Y[fit],
                               ((X[val] - mu) / sd).astype(np.float32), Y[val], seed * 100 + f)
        log.update(fold=f, n_fit=len(fit), n_val=len(val), fit_class_counts=np.bincount(Y[fit], minlength=3).tolist())
        logs.append(log)
        idx = [i for i, row in enumerate(rows) if fold_of[row['group']] == f]
        for p in POSITIONS:
            use = [i for i in idx if rows[i]['pos'][p] is not None and rows[i]['pos'][p] < len(by_key[rows[i]['key']])]
            if not use:
                continue
            xb = np.stack([by_key[rows[i]['key']][rows[i]['pos'][p]] for i in use])
            with torch.no_grad():
                pr = torch.softmax(model(torch.from_numpy(((xb - mu) / sd).astype(np.float32))), -1)[:, 0].numpy()
            out[p][use] = 1 - pr
    return out, logs


# ----------------------------------------------------------------------------- comparators
def fit_predict(make_model, X, y, folds, mask=None):
    mask = np.ones(len(y), bool) if mask is None else mask
    s = np.full(len(y), np.nan)
    for f in range(N_FOLDS):
        tr, te = mask & (folds != f), mask & (folds == f)
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    return s


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=.05, class_weight='balanced',
                                          random_state=0)


def linear_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=LINEAR_C, max_iter=5000, class_weight='balanced'))


def conf_matrix(rows, p):
    ok = np.array([r['conf'][p] is not None for r in rows])
    X = np.array([r['conf'][p] if r['conf'][p] is not None else [0.0] * 6 for r in rows])
    return X, ok


# ----------------------------------------------------------------------------- analysis
def compare(y, g, ens, per_seed, target, comparators, mask):
    """Primary-vs-best-comparator comparison on rows where every involved score exists."""
    ok = mask & ~np.isnan(ens[target])
    for c in comparators:
        ok &= ~np.isnan(ens[c])
    yk, gk = y[ok], g[ok]
    pa = {m: pauc(yk, ens[m][ok]) for m in [target] + list(comparators)}
    best = max(comparators, key=lambda m: pa[m] if pa[m] is not None else -1)
    seed_d = [pauc(yk, per_seed[s][target][ok]) - pauc(yk, per_seed[s][best][ok]) for s in SEEDS]
    ci = paired_boot(yk, ens[target][ok], ens[best][ok], gk)
    return dict(n_rows=int(ok.sum()), positives=int(yk.sum()), n_groups=len(set(gk)), target=target,
                target_pauc=round(pa[target], 4), best_comparator=best, best_comparator_pauc=round(pa[best], 4),
                comparator_paucs={m: (round(v, 4) if v is not None else None) for m, v in pa.items()},
                difference=round(pa[target] - pa[best], 4), seed_differences=[round(d, 4) for d in seed_d],
                difference_ci95=ci, positive_every_seed=all(d > 0 for d in seed_d),
                ci_lower_above_zero=ci is not None and ci[0] > 0)


def analyze(recs, layers, partial=False):
    t0 = time.time()
    rows_all = step_table(recs)
    rows = [r for r in rows_all if r['in_primary'] and r['pos']['line_start'] is not None]
    excluded = dict(after_first_onset=sum(not r['in_primary'] for r in rows_all),
                    no_line_start=sum(r['in_primary'] and r['pos']['line_start'] is None for r in rows_all),
                    trajectories_without_spans=sum(r['token_spans'] is None for r in recs))
    y = np.array([r['y_new'] for r in rows])
    g = np.array([r['group'] for r in rows])
    cond = np.array([r['cond'] for r in rows])
    fam = np.array([r['family'] for r in rows])
    all_groups = [r['arm']['group_id'] for r in recs]
    make, mlp_source = mlp_factory()
    li = {l: layers.index(l) for l in layers}
    per_seed = collections.defaultdict(dict)
    rthd_logs = {}
    Xo, Xf = np.array([r['prior_obs'] for r in rows]), np.array([r['prior_full'] for r in rows])
    Xp = np.array([r['prefix'] for r in rows])
    recs_by_key = {r['key']: r for r in recs}
    d_model = recs[0]['hidden']['states'].shape[2]
    for seed in SEEDS:
        fold_of = group_folds(all_groups, seed)
        folds = np.array([fold_of[gg] for gg in g])
        S = per_seed[seed]
        S['prior_obs_lr'] = fit_predict(lr, Xo, y, folds)
        S['prior_obs_hgb'] = fit_predict(hgb, Xo, y, folds)
        S['prior_full_lr'] = fit_predict(lr, Xf, y, folds)
        S['prior_full_hgb'] = fit_predict(hgb, Xf, y, folds)
        for p in POSITIONS:
            Xc, ok = conf_matrix(rows, p)
            S[f'confidence_lr@{p}'] = fit_predict(lr, Xc, y, folds, ok)
            S[f'confidence_neg_margin@{p}'] = np.where(ok, -Xc[:, 2], np.nan)
            S[f'prior_full_plus_conf_lr@{p}'] = fit_predict(lr, np.hstack([Xf, Xc]), y, folds, ok)
        Xc, ok = conf_matrix(rows, SECONDARY_POSITION)
        S[f'prefix_prior_conf_lr@{SECONDARY_POSITION}'] = fit_predict(lr, np.hstack([Xf, Xc, Xp]), y, folds, ok)
        for l in layers:
            for p in POSITIONS:
                ok = np.array([r['pos'][p] is not None for r in rows])
                Xh = np.zeros((len(rows), d_model), np.float32)
                for i, r in enumerate(rows):
                    if ok[i]:
                        Xh[i] = recs_by_key[r['key']]['hidden']['states'][r['pos'][p], li[l]]
                S[f'linear_L{l}@{p}'] = fit_predict(linear_probe, Xh, y, folds, ok)
            scores, logs = rthd_scores(recs, rows, li[l], seed, fold_of, make, 'line')
            rthd_logs[f'L{l}_seed{seed}'] = logs
            for p in POSITIONS:
                S[f'rthd_L{l}@{p}'] = scores[p]
            if l == PRIMARY['layer']:
                scores, logs = rthd_scores(recs, rows, li[l], seed, fold_of, make, 'fixed10')
                rthd_logs[f'fixed10_L{l}_seed{seed}'] = logs
                for p in POSITIONS:
                    S[f'rthd10_L{l}@{p}'] = scores[p]
        print(f'seed {seed} done ({time.time() - t0:.0f}s)', flush=True)
    methods = list(per_seed[SEEDS[0]])
    ens = {m: np.nanmean(np.stack([per_seed[s][m] for s in SEEDS]), 0) if not np.isnan(per_seed[SEEDS[0]][m]).all()
           else per_seed[SEEDS[0]][m] for m in methods}

    def cheap_at(p):
        return ['prior_obs_lr', 'prior_obs_hgb', 'prior_full_lr', 'prior_full_hgb', f'confidence_lr@{p}',
                f'confidence_neg_margin@{p}', f'prior_full_plus_conf_lr@{p}']

    P, L = PRIMARY['position'], PRIMARY['layer']
    everywhere = np.ones(len(y), bool)
    gate = compare(y, g, ens, per_seed, f'rthd_L{L}@{P}', cheap_at(P) + [f'linear_L{L}@{P}'], everywhere)
    gate['pass'] = gate['positive_every_seed'] and gate['ci_lower_above_zero'] and not partial
    hidden_vs_cheap = {m: compare(y, g, ens, per_seed, m, cheap_at(P), everywhere)
                       for m in (f'rthd_L{L}@{P}', f'linear_L{L}@{P}')}
    S2 = SECONDARY_POSITION
    secondary = compare(y, g, ens, per_seed, f'rthd_L{L}@{S2}',
                        cheap_at(S2) + [f'prefix_prior_conf_lr@{S2}', f'linear_L{L}@{S2}'], everywhere)
    secondary['interpretation'] = ('Prediction of the upcoming operation once any comparison claim is visible; '
                                   'not early warning of the whole step, never used for gating.')

    def method_metrics(mask):
        out = {}
        for m in methods:
            ok = mask & ~np.isnan(ens[m])
            out[m] = full_metrics(y[ok], ens[m][ok])
        return out

    strata = {name: method_metrics(mask) for name, mask in
              (('conditional_steps', cond), ('arithmetic_steps', ~cond), ('family_chain', fam == 'chain'),
               ('family_conditional', fam == 'conditional'))}
    return dict(
        protocol=dict(PRIMARY, secondary_position=S2, seeds=list(SEEDS), folds=N_FOLDS, max_fpr=MAX_FPR,
                      sensitivity_fprs=list(SENS_FPRS), history=HISTORY, mlp=MLP_CFG, linear_C=LINEAR_C, rthd_token_labels='line-anchored AtRisk (fixed10 variant reported)',
                      prior_obs_features=PRIOR_OBS_NAMES, prior_full_extra=PRIOR_FULL_EXTRA, prefix_features=PREFIX_NAMES,
                      rule='primary - best comparator (cheap + linear probe) pAUROC > 0 in every seed AND paired '
                           'problem-bootstrap CI lower bound > 0'),
        partial_data=partial, mlp_source=mlp_source, n_trajectories=len(recs), n_rows=len(rows),
        n_positive=int(y.sum()), n_groups=len(set(g)), excluded_rows=excluded,
        gate1=gate, hidden_vs_cheap_only=hidden_vs_cheap, secondary_pre_op=secondary,
        methods=method_metrics(everywhere), strata=strata, rthd_training_logs=rthd_logs,
        global_target_note='Global-target and corrupted-arm analyses are part of Gate 2.',
        runtime_s=round(time.time() - t0)), ens, rows


# ----------------------------------------------------------------------------- data loading
def load_clean_dev(run, allow_partial):
    design, items = bd.load_items(run)
    planned = sum(1 for it in items if it['role'] == 'dev' and it['arm']['arm'] == 'clean')
    recs = [r for r in bd.load_outputs(run, 'dev', purpose='gate1', with_hidden=False) if r['arm']['arm'] == 'clean']
    partial = len(recs) < planned
    if partial and not allow_partial:
        raise SystemExit(f'dev clean incomplete ({len(recs)}/{planned}); wait, or use --allow-partial for a smoke test.')
    for r in recs:                                   # hidden arrays only for clean trajectories, after the check
        _, npz = bd.out_paths(run, dict(role='dev', problem=r['problem'], arm=r['arm']))
        with np.load(npz) as z:
            r['hidden'] = {k: z[k] for k in z.files}
    return design, recs, partial


def adopt(out_dir, run):
    src = Path(__file__).read_bytes()
    entry = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), gate1_sha256=hashlib.sha256(src).hexdigest(),
                 bench_data_sha256=bd.file_sha(Path(bd.__file__)), run=str(run),
                 visible_before_adoption='aggregate development accuracy via collection status; no step-level '
                                         'detector analysis')
    log = out_dir / 'adoption_log.jsonl'
    prior = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    entry['source_changed_since_first_adoption'] = bool(prior) and prior[0]['gate1_sha256'] != entry['gate1_sha256']
    with log.open('a') as fh:
        fh.write(json.dumps(entry) + '\n')
    return entry, prior[0] if prior else entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, default=HERE / 'bench_runs' / 'v3L1_greedy')
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()
    design, recs, partial = load_clean_dev(a.run, a.allow_partial)
    out = a.run / ('gate1_partial' if partial else 'gate1')
    out.mkdir(exist_ok=True)
    entry, first = adopt(out, a.run)                 # recorded BEFORE any fitting
    report, ens, rows = analyze(recs, design['hidden_layers'], partial)
    report['adoption'] = dict(this_run=entry, first_adoption=first)
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    np.savez_compressed(out / 'oof_scores.npz', keys=np.array([r['key'] for r in rows]),
                        steps=np.array([r['step'] for r in rows]), y=np.array([r['y_new'] for r in rows]),
                        **{m.replace('@', '_at_'): v for m, v in ens.items()})
    gt, sec = report['gate1'], report['secondary_pre_op']
    print(f"\nrows {report['n_rows']} (positives {report['n_positive']}, problems {report['n_groups']}); "
          f"excluded {report['excluded_rows']}; MLP: {report['mlp_source']}")
    print('Primary timing (line_start) comparators, pAUROC:')
    for m, v in sorted(gt['comparator_paucs'].items(), key=lambda kv: -(kv[1] or 0)):
        print(f'  {m:34s} {v}')
    print(f"\nGATE 1 {'PASS' if gt['pass'] else 'FAIL'}{' (partial data: never a pass)' if partial else ''}: "
          f"{gt['target']} {gt['target_pauc']:.3f} vs {gt['best_comparator']} {gt['best_comparator_pauc']:.3f}; "
          f"diff {gt['difference']:+.3f} CI {gt['difference_ci95']} seeds {gt['seed_differences']}")
    for m, c in report['hidden_vs_cheap_only'].items():
        print(f"  [info] {m} vs best cheap ({c['best_comparator']}): {c['difference']:+.3f} CI {c['difference_ci95']}")
    print(f"  [secondary pre_op, not gating] {sec['target']} vs {sec['best_comparator']}: {sec['difference']:+.3f} "
          f"CI {sec['difference_ci95']}")
    print(f'Report: {out / "report.json"}')


if __name__ == '__main__':
    main()
