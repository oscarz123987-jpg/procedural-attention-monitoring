# Temporal-D once-only study: catchable-error detection and a powered repair replication

Written October 13, 2026, after `prepare_temporal_D.py` built the items and BEFORE any Temporal-D answer was
generated. `temporal_d_study.py freeze` hashes this file, the scripts and every detector weight; later steps refuse
to run if anything changes. Results are reported whatever they show.

## Why
Temporal-C (once-only, Oct 13): routing and Lookback tied on detection (65% vs 71%, interval -19 to +6) and on
repair (15 vs 16 net fixes at 80 calls); routing-guided repair beat probe-guided repair by +9 net fixes, interval
-1 to +20 (not confirmed). A post-hoc look at Temporal-C (exploratory, not evidence) suggested that routing leads
on errors that leave room for an alarm (64/70 vs 59/70) and that Lookback's lead came from last-step errors written
1-3 tokens before the answer ends (12/30 vs 1/30, six problems). Development data showed the same "late" group
(27% of errors) but no consistent routing-Lookback difference on it. This study tests both questions with fresh,
larger data.

## Data
`bench_runs/temporal_D_fresh`: Qwen2.5-0.5B-Instruct greedy answers (bf16, explicit greedy loop with hidden-state
capture, the same collector and settings as every earlier collection) to fresh 4-step chain problems, seed
202610131, every problem used in the pilots, Collection A, Temporal-B and Temporal-C excluded. Calibration 150 and
test 600 problems, each with a clean and an irrelevant-sentence arm (300 and 1,200 answers). Difference from
earlier collections: generated on a Linux CPU in the cloud workspace (torch 2.14, transformers 5.19), not on the
Mac; disclosed in the write-up.

## Detectors and rules (identical to TEMPORAL_C_STUDY_PROTOCOL.md)
Frozen 15-member ensembles trained on Temporal-B development: RTHD-style baseline, routing, adapted Lookback Lens
(J3 is dropped). Attention features from one fp32 eager replay. Matched calibration threshold: false alarms on at
most floor(5% x correct calibration problems); alarm = 3 consecutive tokens above threshold before completion;
problem-weighted detection; paired problem bootstrap. Repair action, policies and step rule unchanged; repair runs on
the same machine that generated the answers.

## Definitions (fixed now)
- wrong: answer incomplete, or final state wrong.
- late error: a wrong answer whose first wrong token (global onset) is at most 3 tokens before its last content
  token (end - onset <= 3). catchable error: every other wrong answer (including incomplete ones and those with no
  onset).

## Primary questions (each answered once; two separate questions, each at 95%)
- H1 (detection): routing - Lookback detection on catchable errors (problem-weighted, each method at its own
  matched threshold; false alarms computed on all correct answers as usual). Supported if > 0 with a 95% paired
  problem-bootstrap interval (2,000 draws) above 0, and routing's test false-alarm rate <= 10%.
- H2 (repair): routing - RTHD-style net fixes at a budget of 240 repair calls (20% of 1,200 answers, the same
  fraction as Temporal-C). Supported if > 0 with a 95% paired problem-bootstrap interval (5,000 draws) above 0.

## Secondary (reported, none rescues a primary)
Overall detection for each method and routing - baseline (third replication), routing - Lookback, Lookback -
baseline; late-error detection per method; AUROC; repair at 120 and 240 calls for routing, baseline, Lookback,
confidence and random, with routing contrasts against each; oracle-step ceiling.

## Order of steps
selftest (as Temporal-C) -> collect -> freeze -> capture calibration -> calibrate (thresholds hashed) -> capture test
-> test (once) -> repair plan (hashed) -> preflight (>= 18 of 20 regenerations without the reminder reproduce the
original) -> repair -> report. If the preflight fails, the repair part is reported as not run.

## Scope
One small model, synthetic arithmetic, adapted (not published) RTHD and Lookback. AI assistance (Claude) designed
and ran this study; disclosed.
