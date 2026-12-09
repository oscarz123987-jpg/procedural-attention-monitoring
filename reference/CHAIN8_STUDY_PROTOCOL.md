# 8-step chain study: is routing better than Lookback on answers longer than training? (once only)

Written October 13, 2026, before any answer for this study was generated. `chain8_study.py freeze` hashes this file,
the scripts and every detector weight. The outcome is reported whatever it is, including if routing loses.

## Why, and how this was chosen
On the 6-step length-transfer test (LENGTH_TRANSFER_PROTOCOL.md), an analysis done AFTER the test and not declared in
it showed routing ranking errors better than Lookback: AUROC 0.895 vs 0.827 (paired 95% interval of the difference
+0.023 to +0.113), and at a 1% false-alarm level 60% vs 22% of wrong answers caught. On 4-step tests the two tied.
Eight-step chains were chosen after seeing that result, to test it on fresh, even longer answers. A possible reason
(untested here): Lookback's ratio of attention to the prompt versus the model's own text shifts as answers get
longer, while routing's share of attention among the instructions does not. This study tests the advantage, not the
mechanism.

## Data
`bench_runs/chain8_fresh`: Qwen2.5-0.5B-Instruct greedy answers (same collector, settings and Linux cloud machine as
Temporal-D) to fresh 8-step chains using the configuration selected by CHAIN8_PILOT_DECLARATION.md (decided before
this study's data; recorded in the run design), answer cap 248 tokens, seed 202610151. Calibration 400 and test 300
problems, each with a clean and an irrelevant-sentence arm (800 and 600 answers). Every earlier problem is excluded.

## Detectors
The frozen 15-member ensembles trained on Temporal-B 4-step development (RTHD-style probe, routing, adapted Lookback);
not retrained. Score for ranking = maximum risk up to the answer's last content token. Alarm = risk above threshold
for 3 consecutive tokens before completion.

## Thresholds (calibration data only, never test)
For each method, on the 8-step calibration answers: the 1% threshold allows false alarms on at most
floor(1% x correct calibration problems); the 5% threshold likewise with 5%. Both are hashed before test is opened.
With about 150-250 correct calibration problems, the 1% rule allows only 1-2 false-alarm problems, so the realised
test false-alarm rate will be noisy; it is reported with its interval.

## Primary questions (both answered once, each at 95%; the claim "routing is better than Lookback on 8-step answers"
## is made only if BOTH are supported)
- P1 (ranking): AUROC(routing) - AUROC(Lookback) on test answers (problem-weighted). Supported if > 0 with a paired
  problem-bootstrap 95% interval (2,000 draws) above 0.
- P2 (strict operating point): detection before completion at each method's 1% calibration threshold, routing -
  Lookback. Supported if > 0 with a paired problem-bootstrap 95% interval above 0 and routing's test problem
  false-alarm rate <= 5%.

## Secondary (reported, none rescues a primary)
Same comparisons at the 5% thresholds; routing and Lookback vs the probe; test false-alarm rates with intervals;
AUROC vs the probe.

## Scope
A positive result establishes a specific advantage on longer chains for this model, not a general, professional or
medical one, and does not by itself establish the mechanism. AI assistance (Claude) designed and ran this study.
