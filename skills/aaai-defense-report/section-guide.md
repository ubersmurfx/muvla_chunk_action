# Section guide (length + content)

Use these prompts when drafting each section. Keep total ≤7 pages.

## 1. Title
One line. Prefer specific over broad.
- Good: «Детекция информативных шагов в VLA через surprise метрики чанков и памяти»
- Bad: «Исследование неопределённости в робототехнике»

## 2. Abstract (~120–180 words)
Four beats, one paragraph:
1. Problem (POMDP / long-horizon memory)
2. Approach (what signals / pipeline)
3. What was evaluated (envs, metrics)
4. Finding + contribution (even if qualitative)

## 3. Introduction (~0.6–0.8 page)
- Motivation: local obs insufficient; memory should store sparse informative events
- Gap: pretrained VLA has memory, but no clear **write trigger** from uncertainty
- Existing proxies (action disagreement, visual change) vs prediction uncertainty
- **Contributions** (bullets): instrumentation; metrics; validation protocol; (optional) dual-forward mem gap

## 4. Related Work / Background (~0.5–0.7 page)
Cite only what you use:
- VLA / OpenVLA-OFT / μVLA recurrent memory
- Action chunking / receding horizon
- Surprise & memory: MemUP (local unpredictability → memory)
- Uncertainty proxies: ensemble/variance, BID-style plan inconsistency
Keep theory light: conditional mutual information / local entropy only if you use MemUP framing.

## 5. Problem Formulation (optional, ≤0.5 page)
Define:
- Episode \(t=1..T\), obs \(o_t\), instruction, action chunk \(C_t\in\mathbb{R}^{H\times d}\)
- Memory state \(m_t\)
- Goal: score \(s_t\) high on informative events; optional use as memory-write trigger
Inputs/outputs of the pipeline (eval logs, CSV, plots).

## 6. Method (~1–1.5 pages)
Describe **what exists in code**, not aspirational stacks.
Suggested subsections:
1. Base policy: μVLA + RH inference
2. Chunk-overlap surprise: L2, BID \(\mathcal{L}_B\) with \(\rho\)
3. VLM projected-patch L2 (top/wrist/all)
4. (If implemented) Dual forward: with-memory vs no-memory → `mem_gap`
5. Logging/export: plots + `steps.csv`
Do **not** invent a trained local predictor unless it exists; put it under Future work.

## 7. Theoretical Analysis (usually skip)
Only if you have a real bound/complexity claim.

## 8. Experimental Setup (~0.5–0.7 page)
Must include:
- Envs (e.g. RememberColor*, ShellGame*)
- Checkpoint / memory size
- Inference mode (RH), hardware (e.g. V100)
- Metrics definition + GT event definition if any
- Baselines: at least “no signal” / random peaks / single-metric vs combo

## 9. Results (~0.8–1.2 pages)
- 1–2 figures (episode curves with GT event lines if available)
- 1 table: hit@K, delay, false positives, correlation with failure after peak
- Qualitative rollouts optional (one frame grid max)

## 10. Ablation (optional)
Compare: BID vs VLM vs mem_gap vs combo; \(\rho\) sensitivity; top vs wrist.

## 11. Analysis / Discussion (~0.4–0.6 page)
Interpret: which signal marks cue disappearance vs camera motion; failure modes; whether high surprise predicts performance drop.

## 12. Limitations (optional, short)
Frozen VLA; no expert labels; proxy ≠ calibrated uncertainty; dual-forward cost 2×; sim-only.

## 13. Ethical (usually skip or 2–3 sentences)
Manipulation policies; dual-use of robot learning; no personal data in sim.

## 14. Conclusion
Restate contributions + 2–3 concrete next steps (local predictor, memory-write policy, GT validation at scale).

## 15. Acknowledgments (optional)

## 16. References
Prefer real papers/links used in the project (μVLA, OpenVLA-OFT, MemUP arXiv:2207.13649, BID source if cited). No fake citations.

## 17. Appendix (optional)
Extra plots, hyperparams, pseudocode for BID / dual-forward.
