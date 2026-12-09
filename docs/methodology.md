# Methodology

## Historical architecture

Predictor states are taken strictly before each generated token, at hidden-state indices6,12,18. The original896-wide hidden states concatenate to2688 coordinates. A causal eight-position mean feeds the actual2688→64(ReLU)→2 probe. A residual head receives336 attention features and17 prompt covariates. Its output corrects the positive-minus-negative probe logit. Fifteen paired probabilities are averaged, not fifteen raw logits.

## Attention and regions

Attention block indices5,11,17 correspond to hidden-state indices6,12,18. All 14 query heads per block are used. Token masks identify the current numbered instruction, its adjacent instructions, the union of source instructions and the previous value-bearing line. Original repeated instruction IDs in a worked example are overwritten by later actual-task occurrences. Byte-identical original sources are retained under `reference/`.

For each selected layer/head, channels are current-instruction mass divided by all-instruction mass+1e-8; neighboring-instruction mass on the same denominator; previous-line mass; and previous-line mass×(1−current share). Four end-of-line values and their four changes from line-start values form eight channels. Flatten order is layer, head, channel. Generic-attention channels are prompt mass, generated mass, normalized entropy, peak and their changes. Adapted Lookback features have a **different** layout: all 24 layers×14 query-head ratios, averaged over the line's causal queries. Equal width336 does not imply equal semantics.

Covariates encode add/subtract/multiply, operand/15, step/5, previous/next operation-type and operand matches, followed by eight zeros. Zero padding is preserved for checkpoint parity.

## Learning and alignment

Original residual heads use standardized features, standard-deviation floor0.01, zero initialization, Adam(lr0.001,weight_decay0.01),20epochs and weighted binary cross-entropy with class balancing. The paired aligned probes train separately. See preserved training sources and the genuine exports. New-model training uses the same architectures and basic optimization, but generalized group weighting and explicitly documented SHA-based folds; it is not advertised as byte-identical historical retraining.

A landmark at token index t reads attention at predictor position prompt_length+t−1. The newly observed line boundary becomes available at t. Delta logits remain zero until a landmark arrives, then retain the most recent correction. The final line often supplies no usable pre-completion landmark. `token_regions.py` constructs boundary/region features without correctness labels; original label-driven landmark rules remain in the reference implementation, with empirical parity checked on the packaged development captures.

## Alerts and calibration

Three consecutive strict risk>threshold positions trigger an alarm. A trajectory is detected early only if trigger<last content-token index. Correct-trajectory false alarms count any trigger through that last index, pooled by problem group. Hybrid early detection is the original OR of its component early indicators. The packaged endpoint recount preserves these archived definitions.

Nominal calibration target and achieved evaluation FPR differ. Correct calibration trajectories are grouped; a group's score is its maximum three-position persistence strength. Threshold selection never uses error detections. New calibration scripts require development/calibration/evaluation group separation and bind rules to the trained bundle hash. No claim of a population5% guarantee is implied by an empirical5% calibration target.

## Original and new uncertainty

The historical detection-difference interval resamples the sorted paired groups containing wrong trajectories,2000draws, NumPy seed0. This conditional-positive-group procedure is retained explicitly as `original_paired_interval`. A separately named all-group bootstrap utility is provided for new analyses; do not silently substitute it in historical reproduction. Repair comparisons count fixed and spoiled trajectories separately and preserve recorded call budgets. Retrospective realized-output-token curves are not an advance compute guarantee.
