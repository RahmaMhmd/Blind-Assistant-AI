# KWS test vectors
- `parity_smoke.wav` and `parity_smoke_logmel.f32` are SMOKE data: a synthetic tone. They check that the phone feature extraction matches `src/training/kws_features.py`. They say nothing about accuracy.
- Expected keyword outputs per clip: TBD. They need the trained model and consenting team recordings from Agent A.
- Regenerate with: `python -m src.training.kws_vectors phase3/handoffs/kws_test_vectors`
