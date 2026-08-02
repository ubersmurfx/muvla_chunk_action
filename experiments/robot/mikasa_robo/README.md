# Chunk Surprise Metrics (MIKASA Eval)

Метрики при оценке mu-VLA на MIKASA (`run_mikasa_robo_eval.py`): temporal
surprise планов (overlap L2 / BID), VLM patch surprise и run-level summary.

| Файл | Роль |
|------|------|
| `action_chunk_visualizer.py` | overlap / BID / VLM, per-episode PNG+CSV |
| `chunk_metrics_extra.py` | a7/a14/a15/a16 + кумулятивные операторы (чистый numpy) |
| `chunk_metrics_calibration.json` | константы нормировки (`sigma_p`, `sigma_R`, …) |
| `mikasa_phase.py` | фазы cue/empty/manip, лейбл `important`, overlay |
| `surprise_run_summary.py` | сводка по всему run (`summary.png`, CSV) |
| `run_mikasa_robo_eval.py` | один policy forward на шаг + запись метрик |
| `../../../scripts/chunk_metrics_cli.py` | достать значения метрики по имени |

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

Пайплайн экспортирует ровно 12 метрик. На `t=0` сравнения соседних состояний равны NaN.

## 2. Канонический список

| # | Метрика | Смысл |
|---:|---|---|
| 1 | `overlap_l2_mean` | средний 7D L2 по выровненному overlap action chunks |
| 2 | `bid_lb` | backward BID по полному 7D, фиксированное `rho=0.5` |
| 3 | `vlm_l2_top` | L2 между mean-pooled top-view features после projector |
| 4 | `causal_z_exec_l2` | causal z-score внутреннего ряда `exec_l2` |
| 5 | `cusum_exec_l2` | CUSUM внутреннего ряда `exec_l2` |
| 6 | `ema_dev_exec_l2` | отклонение от прошлой EMA внутреннего `exec_l2` |
| 7 | `memory_cos_dist` | среднее token-wise cosine distance effective memory states |
| 8 | `memory_l2` | среднее token-wise L2 effective memory states |
| 9 | `a7_cos_trans` | косинусное расстояние направлений трансляции |
| 10 | `a14_trans` | физическое расхождение трансляции после контроллера |
| 11 | `a15_rot` | геодезическое расхождение SO(3) после контроллера |
| 12 | `a16_grip` | нормированное расхождение gripper-команды |

Action overlap и BID используют `C_t[tau]` против `C_{t-1}[tau+1]`:

\[
L_2=\frac{1}{H-1}\sum_{\tau=0}^{H-2}\|C_t[\tau]-C_{t-1}[\tau+1]\|_2,
\qquad
L_B=\sum_{\tau=0}^{H-2}0.5^\tau\|C_t[\tau]-C_{t-1}[\tau+1]\|_2.
\]

VLM использует только top-патчи до добавления proprio/MEM. Memory-метрики сравнивают
одноимённые effective tokens после TBPTT/EMA update на соседних model queries.

### Направление и физика (`chunk_metrics_extra.py`)

Те же перекрывающиеся чанки \(P=C_{t-1}[1:H]\), \(Q=C_t[0:H-1]\), но по величинам,
которых сырой L2 не видит. Профиль по горизонтам сворачивается равномерными весами
\(\alpha_h=1/7\); если горизонт неопределён (NaN), веса перенормируются по оставшимся.

| Метрика | Что меряет | Единицы |
|---------|------------|---------|
| `a7_cos_trans` | косинусное расстояние **направлений** трансляции, независимо от величины | \([0,2]\): 0 — одинаково, 1 — перпендикулярно, 2 — противоположно |
| `a14_trans` | евклидово расхождение перемещения после препроцессинга контроллера | \(/\sigma_p\), `1` \(\approx\) 6.25 мм |
| `a15_rot` | геодезическое расстояние на SO(3) между приращениями поворота | \(/\sigma_R\), `1` \(\approx\) 6.31 мрад |
| `a16_grip` | \(\lvert\Delta\text{gripper}\rvert\), нормированный на разброс самой команды | безразмерно |

`a14`/`a15` считаются **после** препроцессинга ManiSkill `pd_ee_delta_pose`
(\(\text{clip}(a_{0:3},\pm1)\cdot 0.1\) м; поворот клипится по норме и умножается на
\(-0.1\) рад, \(R=R_xR_yR_z\)) — то есть меряют расхождение «на роботе», а не в выходе
головы. Обратный переход: `метры = a14_trans * sigma_p`, `радианы = a15_rot * sigma_R`.

Если обе трансляционные команды короче dead zone, `a7_cos_trans = 0` (обе «стоим на
месте» — согласие); если короткая ровно одна — `NaN`, направление почти нулевого вектора
это шум, а не расхождение.

Константы (`sigma_p`, `sigma_R`, `s_grip`, `deadzone_trans`, `alpha`) зашиты в модуль и
продублированы в `chunk_metrics_calibration.json` (там же — на чём откалиброваны).
Перекалибровка — своим JSON того же формата, код править не нужно.

---

### Кумулятивные детекторы границы фазы

Три **причинных** оператора над рядом одной метрики за эпизод (сейчас — `exec_l2`);
используют только прошлое, поэтому годятся и онлайн:

| Колонка | Формула |
|---------|---------|
| `causal_z_exec_l2` | \(z_t=(s_t-\hat\mu_{t-1})/(\hat\sigma_{t-1}+\varepsilon)\) |
| `cusum_exec_l2` | \(S_t=\max(0,\;S_{t-1}+(s_t-\mu-k\sigma))\), база по warm-up окну \(W=5\) |
| `ema_dev_exec_l2` | \(s_t-\text{EMA}_{t-1}\), \(\alpha=0.3\) |

Два отличия от «учебной» формулировки, оба про то, чтобы не выдавать число там, где его
нет: NaN-шаги пропускаются (а не отравляют накопители), и `causal_z` молчит, пока в
прошлом меньше двух конечных значений — стандартное отклонение одной точки равно нулю,
и z-оценка выродилась бы в \(\Delta/\varepsilon \sim 10^7\), забивая все реальные пики.
Вернуть исходное поведение — `cumulative_features(..., min_history=1)`.

---

## 4. Per-episode график и CSV

Панели PNG:

1. overlap L2
2. BID \(\mathcal{L}_B\)
3. VLM top
4. memory cosine / L2
5. физика: `a14_trans` / `a15_rot` (+ `a7_cos_trans` на правой оси)
6. кумулятивные детекторы по `exec_l2`
7. (опц.) sim thumbs

На всех панелях — **фазы MIKASA** (cue / empty / manip) как цветные полосы
и пунктир на переходах.

Колонки CSV (единый список — `EPISODE_CSV_COLUMNS` в `action_chunk_visualizer.py`):

```text
step, phase, phase_changed, important,
overlap_l2_mean, bid_lb, vlm_l2_top,
causal_z_exec_l2, cusum_exec_l2, ema_dev_exec_l2,
memory_cos_dist, memory_l2,
a7_cos_trans, a14_trans, a15_rot, a16_grip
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

`log_chunk_surprise` по умолчанию `true`; BID всегда использует `rho=0.5`.

---

## 7. Единый CLI для выбора данных и метрик

`scripts/chunk_metrics_cli.py` принимает один episode, task с эпизодами или root задач.
Можно выбрать одну, несколько или все 12 метрик. Для нескольких эпизодов `--output`
обязателен; результат — один wide CSV с колонками
`task,episode,step,phase,<selected metrics>`.

```bash
# список имён и встроенная самопроверка (без данных и без GPU)
uv run python scripts/chunk_metrics_cli.py --list
uv run python scripts/chunk_metrics_cli.py --selftest

# Один trace-эпизод: таблица в stdout
uv run python scripts/chunk_metrics_cli.py \
  --input traces_auto/RememberColor5-VLA-v0/ep000_seed4242424242 \
  --metrics bid_lb

# Задача: выбранные колонки в одном CSV
uv run python scripts/chunk_metrics_cli.py \
  --input traces_auto/RememberColor5-VLA-v0 \
  --metrics overlap_l2_mean memory_cos_dist memory_l2 \
  --output metrics_color5.csv

# Root задач: все 12 в каноническом порядке
uv run python scripts/chunk_metrics_cli.py \
  --input traces_auto --metrics all --output metrics_all.csv

# Готовые canonical ep*_l2.csv; обычно auto определяет формат сам
uv run python scripts/chunk_metrics_cli.py \
  --input chunk_surprise/<DATE_TIME> --source run \
  --metrics vlm_l2_top memory_l2 --output metrics_run.csv

# Live rollout остаётся в той же точке входа
CUDA_VISIBLE_DEVICES=0 uv run python scripts/chunk_metrics_cli.py \
  --metrics vlm_l2_top --live --pretrained_checkpoint "$CKPT_DIR" \
  --env_id RememberColor5-VLA-v0 --num_trials 1
```

Строка `t` — пара «чанк с такта `t-1`» против «чанка с такта `t`», как и в live-пайплайне,
поэтому строка 0 у всех временных метрик NaN. Для raw trace `vlm_l2_top` недоступна
(projected patches не сохраняются) и выдаётся как NaN; memory-метрики читаются из
`memory.npz`, если он присутствует. Обработка идёт по одному эпизоду в стабильном
лексикографическом порядке; итоговая сводка показывает finite/NaN и число эпизодов с
недоступными VLM/memory данными. Старый CSV schema отклоняется.


## 6. XGBoost / CatBoost importance classifiers

Код вынесен в отдельную папку [`classifiers/`](../../classifiers/):
`classifiers/xgboost/`, `classifiers/catboost/` (+ `classifiers/common/`).

Вход: 12 метрик → выход: вектор `{0,1}` (важные кадры). Метки из `transition_ticks` → `{k-1, k}`.
Train/val/test: 70/10/20 эпизодов на задачу.

```bash
uv sync --extra boost

# нужен dataset.npz (12 метрик + splits); см. classifiers/README.md
uv run python -m classifiers.xgboost.train \
  --dataset path/to/dataset.npz \
  --out outputs/xgboost/mikasa3

uv run python -m classifiers.catboost.train \
  --dataset path/to/dataset.npz \
  --out outputs/catboost/mikasa3
```
