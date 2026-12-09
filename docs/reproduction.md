# Reproduction

## Three distinct levels

1. **Archived endpoint reproduction (locally verified):** recount original predictions and repair outcomes. No Torch, GPU, base model, new inference or protected data required.
2. **Learned-detector replay (locally verified):** run all 15 genuine exported routing/probe pairs on an archived development feature capture. This verifies the usable NumPy inference path. Original tensor hashes are checked against the original study freeze. Torch-vs-NumPy numeric parity is a separate optional check.
3. **Live LM replay / full regeneration (not locally verified):** install the live extra and supply the exact pinned base model on suitable hardware. Live capture uses eager attention and explicit predictor indexing. Matching endpoint counts alone does not establish this level.

Run `python scripts/reproduce_tables.py --study all`. Expected headline counts: six-step checker222/279 and routing+checker270/279,1/170 and2/170false-alarm groups; eight-step routing130/358 and adapted Lookback51/358, each1/132false-alarm groups. Temporal-D at 240 repair calls: routing53net, probe37net, Lookback54net. The full report includes stronger controls and negative outcomes.

Original evidence payloads and original source/protocol files have integrity manifests. The package does not automatically resolve parent-project paths, open sealed files, retrain on evaluation labels, or regenerate results until they happen to agree. No fresh calibration/confirmation is included. Existing previously evaluated endpoint exports are immutable.

Exact base revision: `7ae557604adf67be50417f59c2c2f167def9a775`. The historical runtime and feature-capture status record this revision. NumPy execution is tested in the recorded local environment; dependency ranges are compatibility declarations, not observations across every version. Live dependencies are pinned in the optional extra; Torch varies by GPU platform and its exact installed version must be recorded.

`python scripts/check_torch_parity.py` is an optional numeric comparison on the genuine archived feature example after installing Torch. It does not download a model. A separately installed larger-model adapter is not a reproduction of the original 0.5B experiment.

When using `--model-path`, verify that local directory independently against the pinned model's official file hashes. Passing a revision to a local-directory loader is not itself proof of the local weights' identity. The package has not verified an external model directory or downloaded a base model during this build.
