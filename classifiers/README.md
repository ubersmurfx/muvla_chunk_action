# Frame-importance classifiers

Models for classifying important frames from the canonical **12 chunk metrics**.

```text
classifiers/
  common/             # FEATURE_NAMES, labels, deterministic 70/10/20 splits, metrics
  importance_mlp/     # pointwise neural baseline
  importance_lstm/    # causal offline + stateful online sequence model
  xgboost/            # boosted-tree baseline
  catboost/           # boosted-tree baseline
```

## Contract

- input: `(T, 12)` float in canonical feature order;
- neural probability output: `(T,)` float32 in `[0, 1]`;
- GT: `meta.json` → `transition_ticks` → frames `k-1` and `k`;
- split: 70 train / 10 validation / 20 test **episodes per task** for
  `RememberColor5`, `TakeItBack`, and `ShellGamePush`.

Raw traces contain eleven directly recoverable metrics. XGBoost/CatBoost accept
the unavailable `vlm_l2_top` as NaN. The neural extractors replay saved camera
frames through the checkpoint so MLP/LSTM training uses all twelve real metrics.

See [`importance_lstm/README.md`](importance_lstm/README.md) for sequence training,
architecture selection, TensorBoard, and online inference.

## XGBoost / CatBoost pipeline

```bash
cd ~/projects/uncertainty_vla/muVLA
uv sync --extra boost

uv run python -m classifiers.extract_features \
  --traces-root /home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto \
  --output-dir outputs/datasets/mikasa3

uv run python -m classifiers.xgboost.train \
  --dataset outputs/datasets/mikasa3/dataset.npz \
  --out outputs/xgboost/mikasa3

uv run python -m classifiers.catboost.train \
  --dataset outputs/datasets/mikasa3/dataset.npz \
  --out outputs/catboost/mikasa3
```

Tree artifacts are `model.json` and `metrics.json`. Offline tree extraction leaves
`vlm_l2_top` as NaN; the other eleven metrics come directly from traces.

```bash
uv run python -m classifiers.xgboost.predict \
  --checkpoint outputs/xgboost/mikasa3/model.json \
  --features episode_features.npy \
  --output important.npy
```
