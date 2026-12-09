# Procedural Attention Monitoring

**Complementary error monitoring for multi-step Qwen reasoning.**

| Checker alone | Hybrid detection | Additional errors caught |
|:---:|:---:|:---:|
| **79.6%** | **96.8%** | **+48** |

Original held-out six-step arithmetic result, Qwen2.5-0.5B-Instruct:222/279 versus 270/279 incorrect trajectories detected. False-alarm problem groups: 1/170 versus 2/170.

### [Try the live detector →](notebooks/01_LIVE_DETECTOR_COLAB.ipynb)
**GPU · Original frozen monitor · Two genuine examples · Editable reasoning**

### [Verify archived results →](notebooks/02_VERIFY_ARCHIVED_RESULTS.ipynb)
**CPU · Individual recorded predictions · No model download**

The notebooks are self-contained. Download one, upload it through Colab's **File → Upload notebook**, and choose **Run all**. The live pilot needs a T4-or-better GPU; CPU verification does not. No GitHub URL or Hugging Face token is needed.

**Launch status:** CPU recounts and cached detector outputs are tested locally. The live notebook is prepared; its clean Colab GPU run and cold-start runtime still need verification. We do not yet claim a measured “under five minutes.”

<!-- HOSTED_COLAB_START -->
[Open live pilot in Colab](https://colab.research.google.com/github/oscarz123987-jpg/procedural-attention-monitoring/blob/main/notebooks/01_LIVE_DETECTOR_COLAB.ipynb) · [Verify archived results in Colab](https://colab.research.google.com/github/oscarz123987-jpg/procedural-attention-monitoring/blob/main/notebooks/02_VERIFY_ARCHIVED_RESULTS.ipynb)
<!-- HOSTED_COLAB_END -->

## What the live pilot shows

- A real error example and a real correct example from the archived six-step study.
- The actual reasoning text, learned risk curve, first alert position, operation-checker result and whether each alert preceded completion.
- An editable continuation that runs new model inference on your text. No hard-coded warnings or cached substitution for edits.

The default GPU demo recomputes internal features on previously generated traces; it does not generate a new answer. Examples were selected for demonstration, not to estimate accuracy. The original six-step threshold is a reference operating point, not a false-alarm guarantee for arbitrary edits.

## What is included

The genuine 15-pair routing/probe ensemble, 15 adapted-Lookback heads, immutable original source references, individual study predictions, tests and methods. All 45 checkpoint hashes match the original six-step study freeze. The detector is learned—not a stand-in attention heuristic.

The research question is complementarity: what can internal monitoring catch that an incomplete verifier misses? Exact recomputation remains stronger when the entire arithmetic task can be checked mechanically.

## Research record

- [Methods](docs/methodology.md) · [artifact audit](docs/artifact_audit.md) · [reproduction](docs/reproduction.md)
- [PRM comparison notebook](notebooks/03_PRM_COMPARISON.ipynb) · [complete PRM audit](results/prm/SCIENTIFIC_AUDIT.md)
- [Model compatibility](docs/model_compatibility.md) · [limitations](docs/limitations.md) · [verification status](docs/verification.md)

The predeclared 5% PRM comparison found no fusion detection gain: 241/279 for PRM versus 238/279 for fusion, with 7/170 versus 6/170 false-alarm groups. Lower-budget exploratory results are reported separately. We do not present the checker-hybrid result as superiority over Qwen's PRM.

## Other workflows

- [Local installation and Python API](docs/local_quickstart.md)
- [Larger Qwen capture, retraining and calibration](docs/larger_qwen.md)
- [Prepared larger-Qwen independent study](notebooks/Larger_Qwen_Independent_Evaluation.ipynb)
- [Study instructions](docs/larger_qwen_study.md)

Larger models require their own trained detector and calibration. An adapter is not a validation result.

## Cite and release

Oscar Zhu (2026), *Identifying a Novel Paradigm for Error Monitoring in Multistage Reasoning through Procedural Attention, Propagation, and Selective Repair*. See [CITATION.cff](CITATION.cff).

Hosted Colab launch URLs above point to the configured GitHub repository. The files must be committed and pushed before those URLs can load. The live GPU pilot remains unverified, and no license grant is implied. Review [release requirements](docs/release_checklist.md) before publication. No review manuscript PDFs or base-model weights are bundled.
