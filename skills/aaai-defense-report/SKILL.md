---
name: aaai-defense-report
description: >-
  Writes a short AAAI-style defense report (≤7 pages) and optional slide outline
  for project defense. Use when the user asks for отчет, AAAI report, defense
  writeup, PDF report for защита, or a structured paper-like report from project
  work (especially μVLA / uncertainty / surprise metrics).
---

# AAAI Defense Report

Write a concise academic-style **PDF report** for project defense using the AAAI-like section order below. Hard limit: **≤ 7 pages** (prefer 4–6). Optional sections only if they add real content.

## When invoked

1. Gather facts from the repo / chat / user (task, method, experiments, results, failures, next steps).
2. Ask only for missing **blocking** facts (metrics numbers, baselines, compute). Do not block on polish.
3. Produce Markdown first (easy to edit), then convert to PDF if asked.
4. Keep claims grounded: separate **done** vs **planned**; never invent numbers.

## Mandatory vs optional sections

Use this structure **verbatim** (same names/order). Mark optional sections as included only when warranted.

```text
1. Title — название работы.                                          [required]
2. Abstract — кратко: проблема, предложенный метод, основные         [required]
   результаты и вклад.
3. Introduction — мотивация, постановка проблемы, ограничения        [required]
   существующих решений и список основных вкладов.
4. Related Work / Background — сравнение с предыдущими               [required]
   исследованиями и необходимая теория.
5. Problem Formulation — формальное описание задачи, обозначения,    [optional]
   входные и выходные данные.
6. Method / Proposed Approach — описание методики: архитектура,      [required]
   алгоритм, функция потерь, обучение и т.д.
7. Theoretical Analysis — доказательства, оценки сложности или       [optional]
   теоретические свойства, если они есть.
8. Experimental Setup — датасеты, метрики, базовые методы,           [required]
   гиперпараметры и вычислительные ресурсы.
9. Results — основные таблицы и графики, сравнение с                 [required]
   baseline-методами.
10. Ablation Study — анализ вклада отдельных компонентов метода.     [optional]
11. Analysis / Discussion — интерпретация результатов, ошибки        [required]
    модели, robustness, sensitivity analysis.
12. Limitations — ограничения метода и сценарии, в которых он        [optional]
    может работать плохо.
13. Ethical or Societal Impact — риски, потенциальный вред,          [optional]
    fairness, privacy и возможное неправильное использование.
14. Conclusion — основные выводы и возможные направления             [required]
    дальнейшей работы.
15. Acknowledgments — благодарности и информация о финансировании.   [optional]
16. References — список литературы.                                  [required]
17. Appendix / Supplementary Material — дополнительные               [optional]
    эксперименты, доказательства, детали реализации и псевдокод.
```

For a tight page budget, **prefer omitting** 7, 10, 13, 15, 17. Keep 5 and 12 if they clarify the POMDP / surprise story in ≤0.5 page each.

## Page budget (target ~5–6 pages)

| Block | Pages |
|-------|-------|
| Title + Abstract + Intro | ~1.0 |
| Related Work + (Problem) | ~0.7 |
| Method | ~1.2 |
| Setup + Results + (Ablation) | ~1.5–2.0 |
| Discussion + Limitations + Conclusion | ~0.8 |
| References | ~0.4 |

Trim Method and Related Work first if over limit. One figure + one table beat three weak plots.

## Writing rules

- Language: **Russian** unless the user asks for English.
- Tone: scientific, short sentences, no marketing.
- Contributions: 2–4 bullets in Introduction; mirror them in Abstract/Conclusion.
- Figures: caption states **what to see** (e.g. “peaks of `bid_lb` align with color-change steps”).
- Negative results are valid: say what was tried and what failed.
- Dual-track clarity for this project family:
  - **Proxy metrics** already implemented (chunk L2 / BID / VLM patch L2 / optional mem-gap).
  - **MemUP-like / local predictor** as planned or partial — label status honestly.

## Workflow checklist

```text
Report progress:
- [ ] Collect: task statement, method, metrics, envs, hardware, numbers
- [ ] Decide which optional sections to include
- [ ] Draft Title + Abstract + contribution bullets
- [ ] Draft Method + Setup (enough to reproduce)
- [ ] Draft Results (tables/figs) + Discussion
- [ ] Conclusion + References
- [ ] Cut to ≤7 pages; remove fluff
- [ ] (Optional) Slide outline for 5 min talk
- [ ] (Optional) Export PDF into repo root / docs/
```

## Output files

Default paths (adjust if user specifies):

- `docs/defense_report.md` — editable source
- `docs/defense_report.pdf` — only if user asks to compile
- `docs/defense_slides_outline.md` — 5-minute talk outline aligned with defense brief

Repo for defense must contain **code + PDF report**; last commit deadline is external — remind the user, do not invent dates in the paper body.

## 5-minute talk mapping (if asked)

Map report → slides (any count, fit timing):

1. Task / problem (POMDP, when to write memory)
2. What we did (metrics pipeline, dual-forward idea, plots) — include process even if incomplete
3. Results / observations
4. Future work
5. Put **project number** on every slide (ask user for the number)

## Extra references

- Per-section prompts and length targets: [section-guide.md](section-guide.md)
- μVLA / surprise project fill-in template: [muvla-uncertainty-outline.md](muvla-uncertainty-outline.md)
