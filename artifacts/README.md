# Genuine detector artifacts

45portableNPZ files:15routing residual heads,15paired hidden-state probes and15 adapted Lookback residual heads. These are trained detector artifacts, **not** base-LM weights. Original source tensor values were exported without fitting. Hashes match the original six-step freeze. No random replacement model is used.

The full original routing bank is loaded from this directory by `load_monitor(checkpoint_path="artifacts")`. The directory is the checkpoint argument; no fictitious single `routing_detector.pt` file is assumed. Fifteen paired probabilities are averaged.

The adapted Lookback feature function and genuine exported heads are included for audit and extension. Endpoint reproduction includes its original results; a separate end-to-end public live Lookback evaluation has not been run locally.

Do not reuse these heads on a bigger Qwen model. Licensing/redistribution permissions must be confirmed before making this private release candidate public.
