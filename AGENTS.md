# Research repository instructions

- The original learned detector and archived outputs are the source of truth. Never fabricate weights, examples, performance, or missing details; never replace it silently with a heuristic.
- `reference/`, `artifacts/`, and `results/archived/` are immutable provenance assets. Check hashes before use. Synthetic unit fixtures are engineering tests, never research evidence.
- Preserve grouped splits, paired resampling, three-position strict-threshold alarms, predictor-token alignment and the separate pre-completion endpoint. No future-token information in a prediction.
- Never choose thresholds using test outcomes. Report nominal calibration target and achieved group FPR separately. Do not open any external reserved partition by default.
- The original validated configuration is Qwen2.5-0.5B-Instruct. Bigger Qwen adapters are experimental until live parity, target-model training, calibration and independent evaluation pass. Never load0.5B heads or thresholds on a larger model.
- Do not include unpublished manuscript PDFs, base-model weights, private paths, credentials or clinical data. Publication/license permissions remain a separate release decision.
- Run `python -m unittest discover -s tests -v`, the archived demo and endpoint reproduction before completing changes. Explicitly report skipped GPU/training checks.
- Do not edit the parent research project's synced files or broaden its file-access boundary.
