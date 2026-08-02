# Classifiers (XGBoost / CatBoost)

Отдельный пакет для бинарной классификации важных кадров по **12 chunk-метрикам**.

```
classifiers/
  common/       # FEATURE_NAMES, labels, splits 70/10/20, metrics
  xgboost/      # model / train / predict
  catboost/     # model / train / predict
```

## Контракт

- вход: `(T, 12)` float
- выход: `(T,)` uint8 ∈ `{0, 1}`
- GT: `meta.json` → `transition_ticks` → кадры `k-1` и `k`
- split: 70 train / 10 val / 20 test **эпизодов** на задачу  
  (`RememberColor5`, `TakeItBack`, `ShellGamePush`)

## Полный пайплайн (из папки georgiy)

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

`vlm_l2_top` offline = NaN; остальные 11 метрик из traces. Артефакты: `model.json` + `metrics.json`.

## Predict

```bash
uv run python -m classifiers.xgboost.predict \
  --checkpoint outputs/xgboost/mikasa3/model.json \
  --features episode_features.npy \
  --output important.npy
```
