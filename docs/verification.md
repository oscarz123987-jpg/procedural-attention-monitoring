# Observed verification — 6 December 2026

## Passed here

- All 45original routing/probe/adapted-Lookback checkpoint hashes match the original six-step study freeze. Portable exports contain the original tensor values, without retraining.
- 16 engineering tests passed; 2 optional Torch-dependent tests were explicitly skipped. Tests cover region boundaries, attention normalization/channel ordering/dimensions, grouped calibration, strict persistence, grouping, hybrid OR, future-state causality, spoil accounting, original-weights rejection on a larger model, deterministic genuine inference and dynamic target dimensions.
- The label-free boundary parser matches all 48 previously captured development trajectories used in its parity fixture.
- The new routing/generic feature extraction agrees **exactly** with the preserved original feature function on a synthetic causal-attention fixture. This is an engineering parity check, not performance evidence.
- The genuine 15-pair cached routing/probe demo runs. The same example also runs the genuine15 adapted-Lookback heads.
- Archived six-step, eight-step and repair endpoint counts reproduce; weighted AUROC and historical detection-difference bootstrap intervals also run from individual predictions.
- Editable package installation, installed public API import from outside the checkout, and `pip check` passed in a temporary environment sharing the supplied runtime's NumPy packages. This is not a claim of a fully isolated dependency-resolution test.
- All public package/script sources parse. Lightweight CI and a separate manually triggered trusted-GPU workflow are included.

## Not run here

- Torch-vs-NumPy numeric parity on the genuine cached trajectory. The command is provided; Torch is absent in the supplied lightweight runtime.
- Synthetic target-width Torch training smoke test. It is included as an optional test, not silently counted as passed.
- Pinned live0.5B feature replay. `run_demo.py --live` requires Torch/Transformers/model files and will check original cached feature parity rather than merely printing a result.
- Any actual larger-Qwen model loading, capture, training, calibration or performance qualification.
- Fully isolated install resolving all optional live/GPU dependencies from scratch.

## Release status

**Private local release candidate, not a completed public release or a validated larger-model detector.** No remote repository was created, no manuscript PDF was uploaded, no model weights were downloaded, and no new reserved examples were read. Remaining requirements are clean GPU verification, permission/license decisions, confirmation of the actual review manuscript policy and an independent release review.
