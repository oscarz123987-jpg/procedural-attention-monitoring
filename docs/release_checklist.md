# Private release checklist

- [x] Genuine trained artifacts located and checked against original freeze.
- [x] Original code/protocol references and prediction-level provenance retained.
- [x] No base-model weights or manuscript PDFs included.
- [ ] Confirm permissions/license for code, detector weights and archived outputs. No license is asserted yet.
- [ ] Identify the exact AAAI manuscript and check applicable sharing/anonymity policy. Do not infer it from a different TMLR draft.
- [ ] Run numeric Torch parity and a pinned live0.5B replay on a clean GPU environment.
- [ ] Exercise the new-model capture/training/calibration path before advertising live larger-Qwen support as tested.
- [ ] Independently review public contents for confidential material and claims.
- [ ] Create a private GitHub remote, then publish only after the release checks are complete.

This build has not created a GitHub repository, uploaded files, sent researcher messages or changed any manuscript-sharing settings.
