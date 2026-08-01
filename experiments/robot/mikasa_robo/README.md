# Chunk Surprise Metrics (MIKASA Eval)

Метрики при оценке mu-VLA на MIKASA (`run_mikasa_robo_eval.py`): temporal
surprise планов (overlap L2 / BID), VLM patch surprise и run-level summary.

| Файл | Роль |
|------|------|
| `action_chunk_visualizer.py` | overlap / BID / VLM, per-episode PNG+CSV |
| `mikasa_phase.py` | фазы cue/empty/manip, лейбл `important`, overlay |
| `surprise_run_summary.py` | сводка по всему run (`summary.png`, CSV) |
| `run_mikasa_robo_eval.py` | один policy forward на шаг + запись метрик |

Выход по умолчанию:

```text
chunk_surprise/<DATE_TIME>/<env_id>/
  episode_XXX/epXXX_l2.csv
  episode_XXX/epXXX_l2.png
  summary_episodes.csv
  summary_overall.csv
  summary.png
```

---

## 1. Постановка

Модель — OpenVLA-OFT / mu-VLA с L1 action head. На шаге \(t\) предсказывает
**action chunk** \(C_t \in \mathbb{R}^{H \times 7}\) (\(H=8\)).

В режиме **receding horizon** (обязателен при `use_memory=true`):

1. один forward → chunk \(C_t\);
2. в среду исполняется только \(C_t[0]\);
3. memory state обновляется (TBPTT или EMA), если память включена.

Метрики:

- насколько план **меняется во времени** (overlap / BID);
- насколько **меняется зрение** между шагами (VLM L2).

Это **сырые proxy**, не калиброванная predictive uncertainty \(p(a\mid o)\).

Шаг \(t=0\) для temporal / VLM метрик — NaN (нет предыдущего chunk).

---

## 2. Temporal surprise (overlap L2 / BID)

Между \(C_{t-1}\) и \(C_t\) на overlapping слотах горизонта:

| Метрика | Смысл |
|---------|--------|
| `overlap_l2_mean` | средний L2 по overlapping слотам |
| `overlap_l2_max` | макс. L2 |
| `exec_l2` | L2 только первого слота |
| `bid_lb` | BID \(\mathcal{L}_B\) с \(\rho=0.5\) по умолчанию (ближе к сейчас — больше вес) |

Формула BID:

\[
\mathcal{L}_B = \sum_{\tau=0}^{H-2} \rho^\tau \,\| C_t[\tau] - C_{t-1}[\tau+1] \|_2
\]

Параметр `--bid_rho` (default `0.5`) обычно не нужно указывать.

---

## 3. VLM patch L2

L2 между mean-pooled projected vision patches шагов \(t-1\) и \(t\):

| Колонка | Камера |
|---------|--------|
| `vlm_l2_all` | все патчи |
| `vlm_l2_top` | top |
| `vlm_l2_wrist` | wrist |

---

## 4. Per-episode график и CSV

Панели PNG:

1. overlap L2  
2. BID \(\mathcal{L}_B\)  
3. VLM  
4. gripper  
5. (опц.) sim thumbs  

На всех панелях — **фазы MIKASA** (cue / empty / manip) как цветные полосы
и пунктир на переходах.

Колонки CSV:

```text
step, phase, phase_changed, important,
overlap_l2_*, exec_l2, bid_lb_*, bid_rho,
vlm_l2_all, vlm_l2_top, vlm_l2_wrist
```

| Поле | Правило |
|------|---------|
| `phase` | `cue` / `empty` / `manip` |
| `phase_changed` | 1 на первом шаге новой фазы |
| `important` | 1 в окне ±`--phase_importance_window` вокруг перехода (default 1) |

Фаза **не** в `info["phase"]` — считается из `elapsed_steps` +
`cue_steps_per_env` / `empty_steps_per_env` на unwrapped env.

---

## 5. Run summary

После всех `num_trials`: `summary_episodes.csv`, `summary_overall.csv`, `summary.png`.

Опционально offline (не в eval): `validate_metric_labels.py` — AUROC сырых
метрик vs phase-`important`.

---

## 6. Пример запуска

```bash
CUDA_VISIBLE_DEVICES=0 uv run python experiments/robot/mikasa_robo/run_mikasa_robo_eval.py \
  --pretrained_checkpoint "$CKPT_DIR" \
  --env_id RememberColor5-VLA-v0 \
  --num_trials 30 \
  --use_memory true \
  --log_chunk_surprise true
```

`log_chunk_surprise` по умолчанию `true`; `bid_rho=0.5` тоже по умолчанию.
