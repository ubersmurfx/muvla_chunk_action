# Importance LSTM

Causal sequence classifier over the canonical twelve muVLA chunk metrics. It is
trained offline on complete episodes and supports both complete-episode inference
and online inference with recurrent state. Public predictions are float32
probabilities in `[0, 1]`.

The raw traces contain eleven directly recoverable metrics. Use the existing
neural extractor to replay saved frames through the published checkpoint and
recover the real `vlm_l2_top`. Its `dataset.npz` is shared with ImportanceMLP, so
labels and deterministic 70/10/20 episode splits are exactly identical.

```bash
CUDA_VISIBLE_DEVICES=1 uv run --python 3.10 python -m classifiers.importance_mlp.extract_features \
  --traces-root /home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto \
  --checkpoint /home/daniil/projects/airi_summer_2026/muvla-lab/checkpoints/mu-vla-mikasa-5-m64-k2 \
  --output-dir outputs/importance_lstm/datasets/mikasa3

CUDA_VISIBLE_DEVICES=1 uv run --python 3.10 python -m classifiers.importance_lstm.sweep \
  --dataset outputs/importance_lstm/datasets/mikasa3/dataset.npz \
  --output-dir outputs/importance_lstm/sweep

uv run --python 3.10 tensorboard \
  --logdir outputs/importance_lstm/sweep/runs --port 6006
```

The sweep compares `1x16`, `1x32`, `1x64`, and `2x32` over three seeds. It ranks
architectures only by validation PR-AUC, validation F1, and parameter count. Test
evaluation starts only after the architecture has been selected.

The real-data sweep on 300 episodes selected **`2x32`** (14,433 parameters), which
is now the default. Its mean validation PR-AUC was `0.9232 +/- 0.0041`. Winner-only
test evaluation over three seeds produced PR-AUC `0.9329 +/- 0.0043`, F1
`0.8393 +/- 0.0121`, ROC-AUC `0.9876 +/- 0.0009`, and event recall at one
`0.9953 +/- 0.0066`. Full per-seed and per-task results are in
`outputs/importance_lstm/sweep/sweep_summary.json`.

## Offline inference

```bash
uv run --python 3.10 python -m classifiers.importance_lstm.predict \
  --checkpoint outputs/importance_lstm/sweep/runs/l2_h32/seed20260802/best.pt \
  --features episode_features.npy \
  --output importance_probabilities.npy \
  --labels-output important.npy
```

`importance_probabilities.npy` has shape `(T,)` and dtype `float32`.

## Online inference

```bash
uv run --python 3.10 python -m classifiers.importance_lstm.predict \
  --checkpoint path/to/best.pt --online
```

Send one JSON list of twelve metrics per line. The output contains `probability`
and thresholded `important`. Send `{"reset": true}` before the first row of every
new episode. Use a separate predictor instance for every concurrent environment.
The classifier consumes already-computed live metrics; it does not consume images
or raw traces itself.
