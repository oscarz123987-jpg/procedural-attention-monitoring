# Larger Qwen workflow

The code accommodates target-specific hidden widths, query-head counts, selected layers and tokenization. There are **no trained larger-Qwen monitor weights included**, and no larger-model performance is claimed. Merely running the0.5B head against7B features is invalid.

Official model references: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct and https://huggingface.co/Qwen/Qwen3-8B . Qwen3's chat template has an explicit thinking switch; this adapter records `enable_thinking=False`. This is a protocol choice, not validation on Qwen3 reasoning traces.

## 1. Prepare and pin

```bash
python -m pip install -e '.[live,train]'
python scripts/prepare_model_config.py --model Qwen/Qwen2.5-7B-Instruct --output configs/qwen7b.local.json
```

Config preparation requests metadata only. It derives three quarter-depth layers from the actual model config and retains all query heads. This is an explicit new-model design, not a claim that the original layer/head identities transfer. Dense `qwen2` and `qwen3` configs are admitted; MoE, vision, quantized, sharded and remote API-only backends are not implemented or validated here. Remote APIs without attention/hidden-state access cannot run this detector.

## 2. Capture development trajectories

Create a JSON input with `role: "development"`, `key`, `group`, `prompt` (the **fully formatted** model prompt including assistant Step1 prefill), `generated_text`, and `operations` (ordered `{kind: add|sub|mul, arg: integer}` entries). Optional `y` must contain binary supervised token targets aligned to this target tokenizer, using a declared labeling protocol. Never infer these labels from a model's confidence.

```bash
python scripts/capture_trajectory.py --config configs/qwen7b.local.json \
  --input your_development_trajectory.json --output runs/case001.npz \
  --device cuda --allow-download
```

Create the `runs/` directory first. Set `--model-path` instead for an explicitly supplied local model directory. Downloads are opt-in. Capture defaults to fp32 eager attention and a1024token sequence cap. Weight storage, GPU compute and attention matrices can be large:7B fp32 weights alone are roughly 28 GB before attention/activations. Do not expect this path to fit an8GB Mac or a16GB GPU. Dtype changes would require their own parity/qualification work.

## 3. Train the new bank

Training manifest schema:

```json
{
  "model_name": "Qwen/Qwen2.5-7B-Instruct",
  "revision": "THE_RESOLVED_COMMIT_FROM_CONFIG",
  "config_sha256": "SHA256_OF_THE_EXACT_PINNED_CONFIG_FILE",
  "records": [
    {"key": "example1", "group": "problem1", "role": "development",
     "path": "case001.npz", "sha256": "SHA256_OF_THE_CAPTURE"}
  ]
}
```

Every NPZ must contain `states[T,D]`, `attention[L,F]`, `prior[L,17]`, `indices[L]` and binary `y[T]`. Hashes bind the captures; audit label quality and model/schema identity before training. At least10independent groups are required by the implementation; that minimum is an engineering admission check, not evidence that such a small training set is statistically adequate. Use a competent task model and sufficient errors, and predeclare qualification before collection.

```bash
python scripts/train_detector.py --manifest your_development_manifest.json --output runs/qwen7b_bank
```

The fitter trains15target-specific probe/residual pairs,3seeds×5grouped folds. Each fit excludes its assigned inner-validation and outer held-development groups. Original archived weights are never overwritten. A missing class or incompatible capture fails rather than searching for a favorable seed. This extension is implemented but its training run has not been executed in the packaging environment.

## 4. Calibrate, freeze, evaluate

Separately captured calibration/evaluation manifests carry `model_name`, `revision`, `config_sha256`, `records` with `key`, `group`, `path`, `sha256`, `split`, `wrong`, `end`, and `weight`. `split` is `calibration` or `evaluation`, respectively. The evaluator needs source-adjudicated final labels; do not use model predictions as gold labels.

```bash
python scripts/calibrate_detector.py --manifest your_calibration_manifest.json \
  --artifacts runs/qwen7b_bank --target 0.05 --output runs/qwen7b_threshold.json
python scripts/evaluate_detector.py --manifest your_evaluation_manifest.json \
  --artifacts runs/qwen7b_bank --thresholds runs/qwen7b_threshold.json
```

All groups must be disjoint from training and one another. The scripts bind threshold rules to the trained bundle and record nominal versus achieved FPR. The caller supplies the new data; no parent-project reserved files are discovered or opened. Keep confirmation sealed until methods and acceptance rules are independently frozen.

## Capture-schema binding and later partitions

Add `config_sha256` to every new manifest: the SHA256 of the exact pinned config file, also embedded in each NPZ by the capture command. Training, inference, calibration and evaluation enforce this binding so a same-width but different layer/head/dtype selection cannot slip through. Calibration/evaluation manifests also require the same `revision` as the trained bundle.

Once the new bank is frozen, capture *newly authorized* calibration trajectories with `--role calibration --frozen-bundle runs/qwen7b_bank`. Once thresholds are frozen, capture evaluation trajectories with `--role evaluation --frozen-bundle runs/qwen7b_bank --thresholds runs/qwen7b_threshold.json`. The input JSON's role must match the explicitly admitted role. Development is the default; later roles require the saved freeze and disjoint groups. These are user-supplied new partitions, not permission to open this project's existing reserved data.

A different capture dtype can be selected with `prepare_model_config.py --dtype float16` or `--dtype bfloat16` for a **new** target-model protocol. Retrain and recalibrate under that exact config. The original shipped 0.5B artifacts require the originalfp32 capture protocol. A 7B float16 model has roughly 14 GB of weights before attention/activations; a24GB-or-larger GPU is a more practical starting point than the fp32 path. Memory sufficiency must be measured on the actual sequence length and backend; it is not guaranteed by the adapter.

## Matched learned comparators

The same capture stores procedural, generic-attention and adapted-Lookback features. Train comparator banks under the same folds, probe architecture and optimization:

```bash
python scripts/train_detector.py --manifest your_development_manifest.json --view generic --output runs/qwen7b_generic_bank
python scripts/train_detector.py --manifest your_development_manifest.json --view lookback --output runs/qwen7b_lookback_bank
```

Calibrate each bank independently on the same separately authorized calibration groups, then report achieved FPR and detection at matched operating points. The new-bundle inference API returns `baseline`, `corrected`, and the named `routing`, `generic` or `lookback` view; evaluation output identifies the view. These remain adaptations and must not be described as faithful native published systems without further verification. Include source-aware and applicable exact verifiers rather than treating internal detector comparisons as sufficient practical benefit.
