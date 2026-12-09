"""Benchmark collection with hidden-state capture (Qwen2.5-0.5B-Instruct, CPU, greedy, penalty 1.0).

    python bench_collect.py prepare                 # freeze design + items (no model)
    python bench_collect.py run --max-hours 14      # watchdog parent; resumable; dev first, then sealed roles
    python bench_collect.py status                  # completion; dev-only accuracy check vs the pilot

Per output it saves:
  <key>.json  text, generated token ids, prompt length, token character spans, stop reason, parity flag
  <key>.npz   states [T, L, d] float16: predictor state of EVERY generated token at LAYERS (the state
              that produced token t sees the prompt plus generated tokens < t); per-token p_chosen,
              p_max, entropy, margin(top1-top2) from the raw logits; full prompt+generated ids so any
              later intervention can replay EXACTLY the same tokens (no text re-tokenization).
Greedy decoding is done by an explicit loop (argmax of raw float32 logits, KV cache), so the stopping rule
is identical to the v3 pilot and capture alignment is explicit. For the first --parity items of the run,
the same prompt is also decoded with model.generate and the token ids are compared; mismatches are
recorded in parity.json and printed, never hidden.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import bench_data as bd

HERE = Path(__file__).resolve().parent
RUN_DEFAULT = HERE / 'bench_runs' / 'v3L1_greedy'
MIN_FREE_GIB = 4.0


def finished(text, n_steps):
    import dev_pilot_v3 as v3
    return v3.finished(text, n_steps)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


# ----------------------------------------------------------------------------- capture
def greedy_capture(model, prompt_ids, cap, layers, eos_ids, stop_fn, decode_fn):
    """Explicit greedy decoding with aligned predictor-state capture.
    prompt_ids: LongTensor [1, P]. Returns ids, states [T, L, d] float32, stats dict, stopped_by."""
    import inspect
    import torch
    keep = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}
    ids, states = [], []
    stats = {k: [] for k in bd.STATS}
    stopped_by = 'cap'
    with torch.inference_mode():
        out = model(input_ids=prompt_ids, use_cache=True, output_hidden_states=True, **keep)
        for _ in range(cap):
            logits = out.logits[0, -1].float()
            states.append(np.stack([out.hidden_states[l][0, -1].float().cpu().numpy() for l in layers]))
            p = torch.softmax(logits, -1)
            top2 = torch.topk(p, 2)
            tok = int(torch.argmax(logits))
            stats['p_chosen'].append(float(p[tok]))
            stats['p_max'].append(float(top2.values[0]))
            stats['margin'].append(float(top2.values[0] - top2.values[1]))
            stats['entropy'].append(float(-(p * torch.log(p.clamp_min(1e-30))).sum()))
            ids.append(tok)
            if tok in eos_ids:
                stopped_by = 'eos'
                break
            if stop_fn(decode_fn(ids)):
                stopped_by = 'last_step_rule'
                break
            if len(ids) >= cap:
                break
            out = model(input_ids=torch.tensor([[tok]]), past_key_values=out.past_key_values, use_cache=True,
                        output_hidden_states=True, **keep)
    return ids, np.stack(states), {k: np.array(v, np.float32) for k, v in stats.items()}, stopped_by


def generate_reference(model, prompt_ids, cap, eos_ids, stop_fn, decode_fn):
    """model.generate with the pilot's settings and stopping rule, for parity checking only."""
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
    p_len = prompt_ids.shape[1]

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return stop_fn(decode_fn(input_ids[0, p_len:].tolist()))

    gc = GenerationConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=cap, eos_token_id=list(eos_ids),
                          pad_token_id=list(eos_ids)[0])
    with torch.inference_mode():
        out = model.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), generation_config=gc,
                             stopping_criteria=StoppingCriteriaList([Stop()]))
    return out[0, p_len:].tolist()


def token_spans(ids, decode_fn, text):
    spans, prev = [], ''
    for i in range(len(ids)):
        cur = decode_fn(ids[:i + 1])
        if not cur.startswith(prev):
            return None
        spans.append([len(prev), len(cur)])
        prev = cur
    return spans if prev == text else None


def to_f16(states):
    if np.abs(states).max() > 60000:
        return states.astype(np.float32)
    return states.astype(np.float16)


def collect(run, model, tok, eos_ids, items=None, max_seconds=None, parity=3, model_info=None, disk_check=True):
    """Collect every not-yet-saved item in order. Returns number collected in this call."""
    import torch
    run = Path(run)
    design, all_items = bd.load_items(run)
    items = all_items if items is None else items
    d_hash, layers, cap = bd.sha(design), design['hidden_layers'], design['cap']
    parity_path = run / 'parity.json'
    parity_log = json.loads(parity_path.read_text()) if parity_path.exists() else []
    if any(not entry['match'] for entry in parity_log):
        raise RuntimeError('Recorded parity mismatch; resolve it before resuming collection.')
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    start, n = time.monotonic(), 0
    for it in items:
        jp, npz = bd.out_paths(run, it)
        if jp.exists():
            continue
        if max_seconds is not None and time.monotonic() - start > max_seconds:
            print('Time limit reached; rerun the same command to resume.', flush=True)
            break
        if disk_check and n % 25 == 0 and shutil.disk_usage(run).free / 2**30 < MIN_FREE_GIB:
            print(f'Free disk below {MIN_FREE_GIB} GiB; stopping safely.', flush=True)
            break
        n_steps = len(it['problem']['steps'])
        chat = tok.apply_chat_template([dict(role='user', content=it['arm']['prompt'])], tokenize=False,
                                       add_generation_prompt=True) + it['arm']['prefill']
        prompt_ids = tok(chat, return_tensors='pt', add_special_tokens=False)['input_ids']
        stop_fn = lambda text: finished(text, n_steps)
        ids, states, stats, stopped_by = greedy_capture(model, prompt_ids, cap, layers, eos_ids, stop_fn, decode)
        text = decode(ids)
        par = None
        if len(parity_log) < parity:
            ref = generate_reference(model, prompt_ids, cap, eos_ids, stop_fn, decode)
            par = ref == ids
            parity_log.append(dict(key=bd.item_key(it), match=par, n_capture=len(ids), n_generate=len(ref)))
            atomic_json(parity_path, parity_log)
            if not par:
                print(f'WARNING parity mismatch on {bd.item_key(it)}: explicit loop != model.generate', flush=True)
                raise RuntimeError('Parity mismatch recorded; stopping before saving this trajectory.')
        spans = token_spans(ids, decode, text)
        if spans is None:                      # fall back to per-token pieces; never crash an overnight run
            pieces = [decode([t]) for t in ids]
            pos, spans = 0, []
            for pc in pieces:
                spans.append([pos, pos + len(pc)])
                pos += len(pc)
            if ''.join(pieces) != text:
                spans = None
                print(f'WARNING token spans unavailable for {bd.item_key(it)}', flush=True)
        atomic_npz(npz, states=to_f16(states), all_ids=np.array(prompt_ids[0].tolist() + ids, np.int32),
                   prompt_len=np.array(prompt_ids.shape[1]), **stats)
        atomic_json(jp, dict(key=bd.item_key(it), item_hash=bd.sha(it), design_hash=d_hash, text=text,
                             gen_ids=ids, prompt_len=int(prompt_ids.shape[1]), n_tokens=len(ids), cap=cap,
                             stopped_by=stopped_by, token_spans=spans, parity_checked=par,
                             model_info=model_info or {}))
        n += 1
        if n % 25 == 0:
            done = sum(bd.out_paths(run, i)[0].exists() for i in all_items)
            rate = (time.monotonic() - start) / n
            print(f'{done}/{len(all_items)} saved; {rate:.1f} s/item; ~{(len(all_items) - done) * rate / 3600:.1f} h left',
                  flush=True)
    return n


def worker(run, max_hours, parity):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    design, _ = bd.load_items(run)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(design['model'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(design['model'], local_files_only=True, dtype='auto').eval()
    n_layers = model.config.num_hidden_layers
    if max(design['hidden_layers']) > n_layers:
        raise SystemExit('Hidden layer index out of range for this model.')
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    info = dict(revision=getattr(model.config, '_commit_hash', None), torch=torch.__version__,
                transformers=transformers.__version__, dtype=str(model.dtype), device='cpu', threads=4,
                eos_ids=sorted(eos_ids), num_hidden_layers=n_layers)
    import hashlib
    info['tokenizer'] = dict(name=tok.name_or_path, tokenizer_class=type(tok).__name__,
                            backend_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
                            chat_template_sha256=hashlib.sha256(str(tok.chat_template).encode()).hexdigest())
    info['generation_settings'] = dict(design['decoding_settings'], max_new_tokens=design['cap'],
                                       eos_token_id=sorted(eos_ids), pad_token_id=sorted(eos_ids)[0],
                                       stopping_rule='dev_pilot_v3.finished')
    rpath = Path(run) / 'runtime.json'
    if rpath.exists() and json.loads(rpath.read_text()) != info:
        raise SystemExit('Runtime (model revision / library versions / dtype) changed; use a new run directory.')
    atomic_json(rpath, info)
    collect(run, model, tok, eos_ids, max_seconds=max_hours * 3600, parity=parity, model_info=info)


def supervise(a):
    import psutil
    import dev_pilot as v1
    design, items = bd.load_items(a.run)
    est = design['n_items'] * 60 * len(design['hidden_layers']) * 896 * 2 / 2**30
    free = shutil.disk_usage(a.run).free / 2**30
    if free < est + MIN_FREE_GIB:
        raise SystemExit(f'Free disk {free:.1f} GiB < estimated {est:.1f} GiB + {MIN_FREE_GIB} GiB reserve.')
    level, swap0 = v1.memorystatus(), psutil.swap_memory().used / 2**30
    if level is None:
        raise SystemExit('Cannot read kern.memorystatus_level; not starting (watchdog would be blind).')
    if level < v1.LIMITS['min_start_memorystatus']:
        raise SystemExit(f'Memory pressure too high to start (level {level}); nothing loaded.')
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'worker', '--run', str(a.run),
                              '--max-hours', str(a.max_hours), '--parity', str(a.parity)])
    proc, reason = psutil.Process(child.pid), None
    try:
        while child.poll() is None:
            try:
                rss = proc.memory_info().rss / 2**30
            except psutil.NoSuchProcess:
                break
            lv, growth = v1.memorystatus(), psutil.swap_memory().used / 2**30 - swap0
            if lv is not None and lv < v1.LIMITS['min_running_memorystatus']:
                reason = f'memory pressure level {lv}'
            elif growth > v1.LIMITS['max_swap_growth_gib']:
                reason = f'swap grew {growth:.2f} GiB'
            elif rss > v1.LIMITS['max_child_rss_gib']:
                reason = f'worker RSS {rss:.2f} GiB'
            if reason:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                break
            time.sleep(v1.LIMITS['poll_seconds'])
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
    if reason:
        print(f'Watchdog stopped the worker ({reason}). Saved outputs are intact; rerun to resume.')
    elif child.returncode:
        raise SystemExit(child.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['prepare', 'run', 'status', 'worker'])
    ap.add_argument('--run', type=Path, default=RUN_DEFAULT)
    ap.add_argument('--selected', type=Path, default=bd.SELECTED_DEFAULT)
    ap.add_argument('--controls', type=Path, help='optional preregistered-controls file; its sha256 is frozen')
    ap.add_argument('--max-hours', type=float, default=14)
    ap.add_argument('--parity', type=int, default=3, help='first N items also decoded with model.generate')
    a = ap.parse_args()
    if a.command == 'prepare':
        design, items = bd.prepare(a.run, a.selected, a.controls)
        print(f"Frozen benchmark: {design['n_items']} items -> {a.run}. Duplicates skipped: "
              f"{design['duplicate_problems_skipped']}. No model loaded.")
    elif a.command == 'run':
        supervise(a)
        print(json.dumps(bd.status(a.run), indent=2))
    elif a.command == 'worker':
        worker(a.run, a.max_hours, a.parity)
    else:
        print(json.dumps(bd.status(a.run), indent=2))


if __name__ == '__main__':
    main()
