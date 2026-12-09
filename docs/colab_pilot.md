# Colab entry points

1. `notebooks/01_LIVE_DETECTOR_COLAB.ipynb`: original pinned Qwen0.5B, frozen learned ensemble, two selected original six-step traces, real scores/alerts and an optional editable continuation. The package is embedded, so it needs no repository URL, ZIP upload or token. Select T4 GPU and Run all. Installation and model downloads require network access. The main GPU worker has a 600-second timeout; setup has a 180-second install timeout. Failures preserve outputs and never switch silently to a cached demo.
2. `notebooks/02_VERIFY_ARCHIVED_RESULTS.ipynb`: CPU-only endpoint recount from original prediction/repair records. No GPU or base-model download. Self-contained.
3. `notebooks/03_PRM_COMPARISON.ipynb`: CPU-only recount of already-completed PRM and fusion decisions. No 7B inference or threshold fitting. The primary 5% result was negative; exploratory low-budget findings remain identified as such.

## Demonstration semantics

The live pilot is **model inference on archived reasoning**, not fresh answer generation. It extracts actual hidden states and attention, runs all 15 original routing/probe pairs and applies the frozen six-step reference threshold. Label text is only displayed as historical context and is not used to compute predictions. The displayed warning, first alert and score trace come from inference. The error example's archived cached trigger is 41 and the checker trigger 48; those are parity references, not hard-coded display outcomes. The correct example has no cached alarm.

Changing the second continuation triggers a new forward pass. The source procedure remains fixed. An edit is exploratory; the pilot does not assign an unverified gold label or claim a new operating-point FPR. Repeated display of a saved run is explicitly labeled as saved output. Rerunning a failed GPU worker is not an automatic fallback or scientific study retry.

## Local versus hosted links

No GitHub remote is configured. README links therefore point to downloadable local notebooks, not nonexistent hosted launches. Upload any notebook via Colab's File→Upload notebook. If a repository is later published, `scripts/release/configure_colab_links.py` can add actual launch badges using its real URL. A local filesystem path cannot serve as a GitHub-hosted Colab URL.

## Readiness gate

Before outreach claims a tested one-click live pilot, execute notebook 01 in a fresh Colab GPU session, retain its small outputZIP, confirm genuine model inference, review the actual warning/checker results and record total cold-start duration. The current build validates notebook syntax, payload integrity, cached outputs and CPU recounts—not the cloud runtime or a five-minute promise.
