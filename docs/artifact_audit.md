# Artifact audit — 6 December 2026

This repository packages the existing learned detector, not a new attention heuristic.

## Available original artifacts

- `detector_integration/multistep/attention_provenance_fit.py` and `attention_provenance_robustness.py`: original standardized 353-input residual linear heads, class-balanced weighted BCE, Adam, 20 epochs.
- `attention_confirmation.py`: exact 3-seed × 5-fold ensemble pairing and prompt covariates.
- `temporal_experiment.py`, `rthd_propagation.py`: original 2688 → 64 → 2 hidden-state probe and causal eight-state rolling average.
- `midline_routing_dev.py`, `attention_confirmation_capture.py`: original attention features and token offsets.
- Fifteen genuine routing checkpoints plus fifteen genuine paired probe checkpoints exist under Temporal-B development. Their source hashes and portable exports are recorded separately.
- `length_transfer_study.py`, `temporal_c_study.py`, `followup_studies.py`: original study, inference and adapted comparator implementations.
- Existing manuscript reproduction bundle contains individual six-step, eight-step and Temporal-D predictions, recorded repair decisions/outcomes, and integrity manifests. These are previously evaluated research outputs, not unopened confirmation sets.

## Traceability

| Result | Original implementation | Archived endpoints | Checkpoint requirement |
|---|---|---|---|
| Six-step checker 222/279; hybrid 270/279; FA groups 1/170 → 2/170 | length_transfer_study.py; checker_reference.py; operation_guard_audit.py | six_predictions.json | Frozen 15 routing/probe pairs for inference; no weights needed to recount saved predictions |
| Eight-step routing 130/358 versus adapted Lookback 51/358 | chain8_study.py; temporal_c_study.py | eight_predictions.json | Model-specific routing/probe and adapted Lookback heads |
| Temporal-D repair routing 53 versus probe 37 net fixes at 240 calls | temporal_d_study.py | temporal_repair_plan.json; temporal_repairs.json | Saved selections suffice for endpoint recount; new generation requires pinned LM and original prompts |

## Discrepancies and unavailable evidence

1. The original implementation reads **14 heads at each of layers 5, 11, 17**, zero-based: 42 layer/head pairs, eight channels each = 336. “14 selected heads across three layers” is misleading.
2. The 17 prompt features include eight zero padding entries; preserve them for checkpoint compatibility.
3. Hidden-state indices 6, 12, 18 refer to post-block hidden states; attention indices 5, 11, 17 refer to blocks. Do not conflate the indexing conventions.
4. The final alert distinguishes a trigger through completion from an **early** trigger strictly before the last content-token index. False alarms use any trigger on a correct trajectory, pooled within problem group. Preserve this asymmetry.
5. Original operation checking is partial. It is not exact arithmetic recomputation. The archived recomputation reference uses annotated onset and must not be advertised as a deployable label-free implementation.
6. The original 22-page STS PDF was read. A nine-page anonymous TMLR draft exists, but the specifically described AAAI manuscript was not identified in the permitted project. Its sharing restriction is user-reported, not independently verified. No manuscript PDF is included for distribution.
7. Larger Qwen models have no qualified detector checkpoints in this package. A model adapter or successful feature extraction is not scientific validation. Separate training, calibration and evaluation are required.
8. The newly prepared package's live LM extraction/training path requires PyTorch/Transformers. The lightweight environment can verify exported detector arithmetic and archived endpoints, but cannot establish live-model parity without those dependencies and the pinned base model.

No reserved calibration or confirmation data are to be opened or repackaged. Original sources are copied read-only into `reference/`; originals remain untouched. No base-model weights, clinical images, personal documents, tokens or manuscript PDFs belong in this release.
