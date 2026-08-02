# Importance MLP

Pointwise classifier over the canonical twelve muVLA chunk metrics. Training is
offline; the saved predictor supports both an episode matrix and one causal row at
a time.

The current default hidden dimensions are `32, 16`. They were selected by a
three-seed preliminary sweep over `(32,16)`, `(64,32)`, and `(128,64)` using the
real eleven trace-native metrics and a neutral constant placeholder for the pending
VLM replay. Pass `--hidden-dims H1 H2` to repeat or override the choice; confirm the
selection after extracting real `vlm_l2_top` values.

```bash
# One-time feature extraction. CUDA_VISIBLE_DEVICES remaps the selected GPU to cuda:0.
CUDA_VISIBLE_DEVICES=1 uv run --python 3.10 python -m classifiers.importance_mlp.extract_features \
  --traces-root /home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto \
  --checkpoint /home/daniil/projects/airi_summer_2026/muvla-lab/checkpoints/mu-vla-mikasa-5-m64-k2 \
  --output-dir outputs/importance_mlp/datasets/mikasa3

uv run --python 3.10 python -m classifiers.importance_mlp.train \
  --dataset outputs/importance_mlp/datasets/mikasa3/dataset.npz \
  --run-id mikasa3

uv run --python 3.10 tensorboard \
  --logdir outputs/importance_mlp/mikasa3/tensorboard --port 6006

uv run --python 3.10 python -m classifiers.importance_mlp.predict \
  --checkpoint outputs/importance_mlp/mikasa3/best.pt \
  --features features.npy --output important.npy
```

The extractor never modifies `traces_auto`. Expensive per-episode VLM values are
cached below the dataset output and reused on subsequent runs.
