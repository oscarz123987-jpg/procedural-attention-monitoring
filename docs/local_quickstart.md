# Complementary Error Monitoring for Multi-Step LLM Reasoning

A learned procedural-attention monitor for errors missed by incomplete operation-level verification.

**270/279 hybrid detections · 222/279 checker alone · 48 additional errors caught**

Historical six-step Qwen2.5-0.5B-Instruct evaluation. False-alarm problem groups increased from **1/170 to 2/170**. These are recorded research results, not deployment performance. Exact recomputation is stronger on fully checkable arithmetic.

This repository includes the **actual 15-member trained routing/probe bank**, the 15 adapted Lookback heads, preserved original source, and individual archived predictions. It does not replace the detector with an attention heuristic. All 45 original checkpoint hashes match the original six-step study freeze.

## Run now: no GPU or base-model download

Python3.10+:

```bash
python -m pip install -e .
python scripts/inspect_environment.py
python scripts/run_demo.py --config configs/qwen2_5_0_5b.yaml
python scripts/reproduce_tables.py --study six_step
python scripts/reproduce_tables.py --study eight_step
python scripts/reproduce_tables.py --study repair
python -m unittest discover -s tests -v
```

The demo runs the genuine learned ensemble on one archived development trajectory's hidden states and attention features. It prints actual probe/routing risk timelines and the operation-checker output. It deliberately does not invent a calibrated alarm for a new application. The trace was previously exposed and is **not** new evaluation data.

Reproduction independently recounts recorded predictions, group false alarms, weighted AUROC, historical paired-bootstrap detection intervals, repair fixes and spoiled correct answers. It does **not** regenerate the original LM outputs. See `results/REPRODUCED_ENDPOINTS.json` for observed checks and `docs/reproduction.md` for the distinction.

## Can it run with larger Qwen models?

For the frozen three-model study, open [Larger_Qwen_Independent_Evaluation.ipynb](../notebooks/Larger_Qwen_Independent_Evaluation.ipynb) in Colab and select L4/A100. See [the study instructions](../docs/larger_qwen_study.md). This notebook is prepared, not an already-completed evaluation.

The adapter and target-model retraining workflow are implemented for **dense Qwen2/Qwen3 architectures**. Larger models do not use the0.5B detector weights. First resolve a model-specific config:

```bash
python -m pip install -e '.[live,train]'
python scripts/prepare_model_config.py \
  --model Qwen/Qwen2.5-7B-Instruct --output configs/qwen7b.local.json
# Or --model Qwen/Qwen3-8B
```

This downloads small metadata/config files, not model weights. It pins the resolved revision, uses the target's actual query-head count, and records architecture-specific layer indices and feature dimensions. For Qwen3, non-thinking mode is explicit. Larger models need suitable GPU memory; eager attention and fp32 are substantially more expensive than ordinary text generation. No larger model was loaded or tested during this packaging work.

Then capture **your development-only trajectories** with `scripts/capture_trajectory.py`, train model-specific probes and residual heads with `scripts/train_detector.py`, calibrate on separate groups with `scripts/calibrate_detector.py`, and evaluate a frozen model/threshold using `scripts/evaluate_detector.py`. Full input formats and commands are in `docs/larger_qwen.md`. These are runnable research interfaces requiring your inputs and hardware, **not** claims of validated larger-model performance. The shipped scripts fail on missing weights, unresolved revisions, incompatible dimensions or split overlap.

## Method

The original configuration reads all 14 query heads in each of attention layers5,11,17 (zero-based):42 head/layer pairs ×8 channels =336 features. Seventeen source-procedure covariates yield353 inputs. Each standardized linear residual correction is added to a paired hidden-state probe logit; probabilities are averaged over3seeds ×5folds. The alert rule requires three consecutive strictly above-threshold positions. Detection before completion and false-alarm grouping preserve the original endpoint definitions.

The operation checker is a separate partial verifier. The hybrid is checker **OR** learned monitor. The adapted Lookback comparator is explicitly an adaptation, not a claim of outperforming the published system unchanged.

## Python interface

```python
from procedural_monitor import load_monitor

monitor = load_monitor(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    checkpoint_path="artifacts",  # genuine full ensemble directory
    config_path="configs/qwen2_5_0_5b.yaml",
)
# Cached real features:
result = monitor.predict(states, attention, prior, indices)
# Opt-in live feature extraction on hardware with the pinned model installed:
# result = monitor.evaluate_trajectory(
#     prompt=user_prompt, generated_text=continuation, operations=operations,
#     prefill=assistant_step1, device="cuda", model_path="/your/model/directory",
# )
```

A cached risk replay, a live feature replay and a new end-to-end evaluation are three distinct capabilities. A warning is not proof of first-error localization or successful repair.

## Research status and release

- [Artifact audit](../docs/artifact_audit.md): available originals, provenance and discrepancies.
- [Methodology](../docs/methodology.md), [reproduction](../docs/reproduction.md), [compatibility](../docs/model_compatibility.md), [limitations](../docs/limitations.md).
- [Verification status](../docs/verification.md): passed local checks and unrun GPU/training checks.
- No manuscript PDFs or base-LM weights are included. No remote repository has been created or published by this build.
- License/redistribution permission remains undecided. Inspect `docs/release_checklist.md` before publication. This is a private release candidate, not an assertion of open-source licensing.

## Citation

Oscar Zhu (2026). *Identifying a Novel Paradigm for Error Monitoring in Multistage Reasoning through Procedural Attention, Propagation, and Selective Repair.* Research report. No DOI or publication venue is claimed; see `CITATION.cff`. Do not distribute an anonymous review manuscript without checking its applicable sharing policy.
