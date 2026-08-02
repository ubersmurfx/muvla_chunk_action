# μVLA uncertainty project — fill-in outline

Use when drafting the defense report for the μVLA / surprise-metrics project. Replace `[…]` with facts from the repo or user.

## Working title options
- Детекция информативных наблюдений в μVLA через метрики surprise экшен-чанков
- Proxy-uncertainty для записи в память VLA в POMDP-манипуляции

## One-sentence problem
В частично наблюдаемых эпизодах (POMDP) предобученной VLA с рекуррентной памятью нужно находить шаги, где локальной информации недостаточно, чтобы маркировать события и (в перспективе) управлять записью в память.

## What was actually built (status checklist)
- [ ] Eval RH + chunk surprise logging (`bid_lb`, L2 overlap, gripper)
- [ ] VLM projected-patch L2 (`vlm_l2_all/top/wrist`)
- [ ] Episode plots + CSV export / `EpisodeDatasetWriter`
- [ ] Dual-forward mem vs no-mem (`mem_gap`) — done / in progress / planned
- [ ] Local predictor / MemUP-like \(s_t\) — planned
- [ ] GT event validation (hit@K) — done / partial / planned
- [ ] Closed-loop memory write on trigger — planned

## Suggested contribution bullets
1. Инструментарий онлайн-метрик surprise для μVLA на MIKASA (L2/BID/VLM).
2. Протокол валидации пиков относительно событий эпизода и падения успеха.
3. (Если готово) Dual-forward disagreement как causal probe зависимости от памяти.
4. Рекомендации по операционализации сигнала (top-K / combo score) без переобучения VLA.

## Method sketch (for §6)
```text
obs_t, instruction, m_t
   ├─ forward WITH memory  → chunk_mem, m_{t+1}
   ├─ (optional) forward WITHOUT memory → chunk_nomem
   ├─ BID / L2 between consecutive chunks (plan revision)
   └─ VLM L2 between projected patches t-1 and t
score_t = f(bid, vlm, mem_gap)
export plots + steps.csv
```

## Experiments to list in §8
- Envs: `[RememberColor5-VLA-v0, ShellGamePush-VLA-v0, …]`
- Checkpoint: `[mu-vla-mikasa-5-m64-k2]`, mem tokens `[64]`, update `[tbptt]`
- Hardware: `[N× V100]`
- N episodes: `[…]`
- Metrics: hit@K vs GT; delay; FP rate; optional success after peak

## Honest narrative for incomplete results
Если численных таблиц мало: показать качественные графики, описать пайплайн, явно отделить гипотезы от измерений, усилить Future work (local predictor, dual-forward, memory write).

## Slide outline (5 min)
1. Задача: POMDP + когда писать в память
2. Подход: proxy surprise на чанках / VLM / (mem gap)
3. Что сделали: код eval, метрики, графики, датасет
4. Что увидели / чего не хватает
5. Дальше: MemUP-like predictor + триггер памяти
