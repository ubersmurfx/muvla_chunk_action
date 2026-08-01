# Пояснительная записка (PZ): метрики сюрприза и фазы MIKASA

**Проект:** μVLA / OpenVLA-OFT на MIKASA-Robo  
**Дата:** 2026-08-01  
**Цель документа:** зафиксировать текущий metrics-only пайплайн: что измеряется,
как устроены фазы/лейблы, какие exploratory-результаты получены.

---

## 1. Постановка задачи

Нужны **inference-time сигналы** по шагам rollout’а μVLA:

1. **Сюрприз / нестабильность плана** — насколько action chunk меняется во времени
   (overlap L2, BID \(\mathcal{L}_B\)).
2. **Сюрприз зрения** — L2 projected vision patches между соседними шагами.
3. **Авторазметка важных кадров** — из фаз среды MIKASA (без ручной разметки),
   только для анализа / offline AUROC, не как live-классификатор.

Это **сырые proxy**, не калиброванная predictive uncertainty \(p(a\mid o)\).

Классификаторы \(F_{\mathrm{imp}}\) / \(F_{\mathrm{fail}}\) и action-sample
(`sample_std`) **убраны из активного eval** (код offline-скриптов может
оставаться в репо, но в запуск не входит).

---

## 2. Что измеряется

На каждом шаге receding-horizon eval — **один** backbone forward.

### 2.1. Temporal surprise (между \(C_{t-1}\) и \(C_t\))

| Метрика | Смысл |
|---------|--------|
| `overlap_l2_mean` | средний L2 по overlapping слотам chunk’ов |
| `overlap_l2_max` / `exec_l2` | max / L2 первого слота |
| `bid_lb` | BID \(\mathcal{L}_B\), \(\rho=0.5\) по умолчанию |

\[
\mathcal{L}_B = \sum_{\tau=0}^{H-2} \rho^\tau \,\| C_t[\tau] - C_{t-1}[\tau+1] \|_2
\]

На \(t=0\) temporal-метрики = NaN (нет предыдущего chunk).

### 2.2. VLM patch L2

| Метрика | Смысл |
|---------|--------|
| `vlm_l2_all` / `vlm_l2_top` / `vlm_l2_wrist` | L2 mean-pooled projected vision patches между \(t-1\) и \(t\) |

### 2.3. Фазы MIKASA (авторазметка)

В `info` ключа `phase` обычно нет. Фаза выводится из `elapsed_steps` +
`cue_steps_per_env` / `empty_steps_per_env`:

```text
cue → empty → manip
```

Фаза и метрики пишутся в момент **query** (до `env.step`). На `epXXX_l2.png`
strip кадров тоже query-time, чтобы смена фазы совпадала с картинкой
(пост-step кадры для mp4 остаются отдельно — иначе рассинхрон на 1 шаг).

| Поле CSV | Правило |
|----------|---------|
| `phase` | `cue` / `empty` / `manip` |
| `phase_changed` | 1 на первом шаге новой фазы |
| `important` | 1 в окне ±`--phase_importance_window` вокруг перехода (default 1) |

На графиках `epXXX_l2.png`: цветные полосы фаз + пунктир на переходах.
Панелей \(u\) / sample_std нет.

---

## 3. Что сделано в коде (файлы)

| Файл | Роль |
|------|------|
| `mikasa_phase.py` | resolve phase, auto-label `important`, overlay на графиках |
| `action_chunk_visualizer.py` | метрики L2/BID/VLM, CSV/PNG, фазы |
| `surprise_run_summary.py` | run-level summary CSV + `summary.png` |
| `run_mikasa_robo_eval.py` | wiring: surprise logging + phase labels |
| `episode_dataset_exporter.py` | optional export steps/episodes |
| `README.md` (mikasa_robo) | краткая документация |

**Offline (не в eval):** `validate_metric_labels.py`,
`train_uncertainty_calibrator.py`, `uncertainty_calibrator.py` —
оставлены для экспериментов, в текущий запуск не подключены.

---

## 4. Выход одного eval-прогона

```text
chunk_surprise/<DATE_TIME>/<env_id>/
  episode_XXX/
    epXXX_l2.csv      # phase + important + L2/BID/VLM
    epXXX_l2.png      # графики + фазы
  summary_episodes.csv / summary_overall.csv / summary.png

rollouts/<DATE_TIME>/episode_*_*.mp4
experiments/logs/EVAL-mikasa_robo-....txt
```

### Команда запуска

```bash
cd /home/georgiy/projects/uncertainty_vla/muVLA
export CKPT_DIR="$(pwd)/my_checkpoints/mu-vla-mikasa-5-m64-k2"

CUDA_VISIBLE_DEVICES=<свободная> uv run python experiments/robot/mikasa_robo/run_mikasa_robo_eval.py \
  --pretrained_checkpoint "$CKPT_DIR" \
  --env_id RememberColor5-VLA-v0 \
  --num_trials 30 \
  --use_memory true \
  --log_chunk_surprise true
```

Дефолты: `log_chunk_surprise=true`, `bid_rho=0.5`, `phase_importance_window=1`,
`num_action_samples=0` (sample path выключен).

---

## 5. Exploratory результаты (сырые метрики vs `important`)

Данные: `chunk_surprise/2026_08_01-11_16_00/RememberColor5-VLA-v0`  
(5 эпизодов RememberColor5; 1 fail / 4 success; SR = 0.80).

N = 5 ep, 88 steps, 25 important (~28%).

| Метрика | AUROC | Point-biserial | mean(important) | mean(other) |
|---------|-------|----------------|-----------------|-------------|
| `overlap_l2_mean` | **0.848** | 0.471 | 0.385 | 0.052 |
| `bid_lb` | **0.841** | 0.477 | 0.919 | 0.090 |
| `vlm_l2_top` | 0.657 | 0.489 | 4.43 | 1.87 |

**Вывод:** L2 и BID лучше всего совпадают с переходами фаз; VLM слабее.
Это корреляция proxy ↔ curriculum phase, не доказательство uncertainty.

Исторически пробовали logistic \(F_{\mathrm{imp}}\) / \(F_{\mathrm{fail}}\) и
`sample_std` — сняты с пайплайна (мало fail’ов для fail-таргета; sample_std
слабее L2/BID; классификатор не нужен для текущего metrics-only режима).

---

## 6. Следующие шаги

1. Собрать больше эпизодов / env (Color3, Shape, Intercept, …) и сравнить
   распределение L2 / BID / VLM.  
2. Решить, нужен ли memory-gate по порогу на сырой метрике (например BID)
   без отдельного классификатора.  
3. Не называть сырые L2/BID «uncertainty» в тексте без отдельной валидации
   против fail / ошибок политики.

---

## 7. Краткие итоги

- Активный пайплайн: **overlap L2, BID (\(\rho=0.5\)), VLM L2** + фазы MIKASA
  (`phase` / `important` в CSV).  
- Калибраторы \(u\) и action-sample uncertainty **не используются**.  
- На маленьком Color5-прогоне L2/BID AUROC ≈ **0.84–0.85** vs phase-important.
