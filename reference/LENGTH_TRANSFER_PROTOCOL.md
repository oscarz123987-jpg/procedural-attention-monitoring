# Length-transfer study (weaknesses #3 and #16), once only

Written October 13, 2026, before any answer for this study was generated. `length_transfer_study.py freeze` hashes
this file, the scripts and every detector weight. Results are reported whatever they show.

## Why
#3: the frozen detectors were never shown to work beyond the 4-step chains they were trained on. Two-variable and
conditional problems are beyond Qwen2.5-0.5B (pre-declared pilots: 2-step conditional failed; 3- and 4-step
two-register 31/40 and 37/40 wrong; constant-only two-register 34/40 and 38/40 wrong), so they cannot be tested with
this model. Of two chain variants piloted (CHAIN_VARIANT_PILOT_DECLARATION.md), 6-step chains qualified (19/40
wrong, 40/40 complete); a reworded prompt format was too easy (5/40 wrong). This study tests transfer to 6-step
chains: 50% longer answers, step positions never seen in training, more steps to track.
#16: on arithmetic, exact recomputation catches nearly every error and no detector can beat it. The practical form of
the question is whether detectors add to a partial text check, the operation guard (weakness_resolution_v1,
operation_guard_audit.alerts, unchanged), which misses wrong carried values and arithmetic slips.

## Data
`bench_runs/length6_fresh`: Qwen2.5-0.5B-Instruct greedy answers (same collector, settings and Linux cloud machine as
Temporal-D) to fresh 6-step chain problems; Temporal-D's generator config except n_steps = 6 and answer cap 192
tokens (28 x 6 + 24); seed 202610141. Calibration 150 and test 300 problems, each with a clean and an
irrelevant-sentence arm (300 and 600 answers).

## Detectors and rules
The frozen 15-member ensembles trained on Temporal-B 4-step development (RTHD-style baseline, routing, adapted
Lookback), with no retraining. Thresholds are re-set on this study's 6-step calibration answers with the usual
matched rule (false alarms on at most floor(5% x correct calibration problems)); the detectors themselves are not
changed. Alarm: 3 consecutive tokens before completion. Problem-weighted detection; paired problem bootstrap
(2,000 draws). Operation guard: alarm at the first token where a completed step equation's operation or operand
differs from its instruction, if before the answer's last content token. Detector-plus-guard: alarm if either alarms.

## Primary questions
- T1 (#3, transfer of the main result): routing - baseline detection on 6-step test answers. Supported if > 0 with a
  95% interval above 0 and routing's test problem false-alarm rate <= 10%.
- G1 (#16, value beyond a partial text check): (routing + guard) - guard detection. Supported if > 0 with a 95%
  interval above 0 and the combined test problem false-alarm rate <= 10%.

## Secondary (reported, none rescues a primary)
Lookback - baseline; routing - Lookback; AUROC; detection on wrong answers the guard misses for routing, Lookback and
baseline, with routing - baseline on that subset (G2); late-error detection; false-alarm rates; exact recomputation
ceiling.

## Order
selftest -> collect -> freeze -> capture calibration -> calibrate (thresholds hashed) -> capture test -> test (once).

## Scope
One model; transfer in length, not in problem family; two-variable and conditional transfer remain untested for this
model. AI assistance (Claude) designed and ran the study; disclosed.
