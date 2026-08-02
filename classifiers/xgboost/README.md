# XGBoost importance classifier

```bash
cd ~/projects/uncertainty_vla/muVLA
uv sync --extra boost

uv run python -m classifiers.xgboost.train \
  --dataset path/to/dataset.npz \
  --out outputs/xgboost/mikasa3

uv run python -m classifiers.xgboost.predict \
  --checkpoint outputs/xgboost/mikasa3/model.json \
  --features features.npy \
  --output important.npy
```
