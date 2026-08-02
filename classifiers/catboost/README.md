# CatBoost importance classifier

```bash
cd ~/projects/uncertainty_vla/muVLA
uv sync --extra boost

uv run python -m classifiers.catboost.train \
  --dataset path/to/dataset.npz \
  --out outputs/catboost/mikasa3

uv run python -m classifiers.catboost.predict \
  --checkpoint outputs/catboost/mikasa3/model.json \
  --features features.npy \
  --output important.npy
```
