# Independent three-model evaluation

The self-contained notebook is `notebooks/Larger_Qwen_Independent_Evaluation.ipynb`.

1. Upload it to Google Colab.
2. Select **Runtime → Change runtime type → L4 GPU or A100 GPU**. T4 does not meet the study's22GiB GPU requirement.
3. Select **Runtime → Run all**. No dataset upload or Hugging Face token is needed.
4. Return `Larger_Qwen_Independent_Results.zip` from the final cell. Export partial results after a stop; do not restart a capture automatically.

The fixed targets are Qwen2.5-1.5B-Instruct,3B-Instruct and7B-Instruct. The notebook resolves and records all exact revisions before any pretrained model generation. Each model receives its own qualification, training, calibration and once-only test. The original0.5B detector weights and thresholds are not reused.

## Design

A qualification-only ladder tries8,12,16and24step procedures. The shortest length meeting the frozen format/error-mix gates is selected. No qualifying length means a recorded stop, not an excuse to inspect or modify the test. Each admitted model uses96development,100calibration and150test problem groups with clean/irrelevant paired answers. Exact new source signatures must be disjoint between phases. Models choosing the same length receive the same source inputs, while each is fitted independently. Models qualifying at different lengths must be reported as separate task conditions, not ranked as an apples-to-apples model-size comparison.

Routing, generic attention and adapted Lookback share identical fitted hidden-state probes within each of15seed/fold pairs. Cheap logistic, cheap gradient boosting and the window-logistic Lookback control use those same fit groups. Confidence, operation checks and complete-number source checks are also included. The original worked example remains, so copying artifacts remain a stated task limitation. These are procedural experiments, not biomedical validation.

The window-logistic comparator preserves the official8token window-mean/LogisticRegression components. Upstream correctness labels are minimum-pooled and then inverted to error risk; equivalently our error labels are maximum-pooled. Procedural source boundaries, global-onset target labels and grouped refitting are explicit task adaptations, not a claim to run the unchanged published benchmark.

Separate negative-group calibration fixes each learned method's5%primary and1%secondary thresholds. Models, source and threshold hashes are frozen before test generation. No operating point is selected using test labels. Reports include achieved FPR, catch counts, paired uncertainty and conservative simultaneous intervals across the three-model comparison family. Hybrid union FPR is reported separately, not assumed to stay at the component target. A positive ranking result alone is not a detection-rate win.

## Runtime and retained artifacts

Allow roughly2–5hours, depending on the GPU, selected procedure lengths and network. This is a planning range, not a measured runtime. Each model has a90minute capture/training cap and15minute download cap; overall supervision has a6hour cap. Qualification failures and guard stops are preserved without automatic retries. The notebook proceeds to the next independently declared model rather than retesting a stopped model.

Lightweight synthetic checks run before downloading pretrained weights, followed by a tiny random Qwen2 GPU replay to check the actual backend and prefix causality. These are engineering checks, not experimental results. The local Mac could not execute the study: free disk was approximately2.6GiB and no suitable GPU environment was connected. No larger-Qwen results exist from preparation alone.

Default export contains all generated source/response records, token IDs, labels, trained monitor/control weights, calibration rules, held-out token-risk streams and reports. Multi-GB raw feature arrays remain on the cloud runtime with their hashes; set the final cell's `INCLUDE_RAW_FEATURES=True` if durable full feature export is wanted. Base-LM weights are never exported and only this study's own cloud-downloaded LM directories are removed after each model. No existing project reserved data are included.

The complete frozen rules are in `experiments/larger_qwen/PROTOCOL.json`. Regenerate the notebook with `python scripts/build_larger_qwen_notebook.py` after any source change **before starting a study**, never to alter an ongoing or evaluated experiment.
