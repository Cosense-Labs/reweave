# Eval Summary

Scores below are from the `mini_eval_results/` JSONL files. `qwen3` is the baseline model while `reweave` is the memory-layer model. Truncated rows are counted as incorrect unless the required answer is present in `content`; answers appearing only in `reasoning_content` are not accepted.

## Tasks and scores

| Eval | What it tests | qwen3 | reweave | Truncated (qwen3 / reweave) |
|---|---|---:|---:|---:|
| AIME (30) | Math problems, `\boxed{}` answer | 15/30 (50.0%) | 17/30 (56.7%) | 15 / 12 |
| GPQA (50) | Multiple-choice science, `Answer: <letter>` | 30/50 (60.0%) | 25/50 (50.0%) | 7 / 15 |
| MGSM subset (75, de/es) | Multilingual grade-school math | 74/75 (98.7%) | 71/75 (94.7%) | 0 / 1 |
| IFEval (120) | Official instruction-following strict/loose checks | — | 96/120 strict (80.0%); 98/120 loose (81.7%) | — / 10 |
| Memory QA (13) | Fill-in-the-blank excerpts (4), multilingual QA (5), English QA (4) over docs in memory | — | 13/13 (100%) | — / 0 |
| Memory summary (4) | Summarize docs in memory; qualitative check | — | no score | — / 0 |
| Tools: normal (20) | Call tools, answer from tool results | 20/20 (100%) | 20/20 (100%) | 0 / 0 |
| Tools: memory (20) | Tool results returned only via memory layer | — | 20/20 (100%) | — / 0 |
| Tools: memory + distractors (20) | Same as above but with unrelated docs between tool caches | — | 18/20 (90.0%) | — / 0 |
| Missing tool results (20) | Abstain/naming missing results without fabrication | — | 1/20 (5.0%) | — / 0 |
| Pushback / missing info (13) | Reject false memory claims; abstain when absent | — | 5/13 (38.5%) | — / 4 |
| Source attribution (23) | Identify if a phrase is from conversation / memory / both / neither | — | 13/23 (56.5%) | — / 0 |
| Verbatim recall (14) | Recall conversation, memory, or both | — | mean `token_f1` 0.918 | — / 0 |
| Empty memory (17) | Coherent reasoning when the memory layer is empty | — | no score | — / 0 |

## Truncation and comparison

- A row with `finish_reason == "length"` and no usable answer already written in `content` is marked incorrect.
- Truncation matters for the AIME/GPQA comparison:
  - **AIME:** reweave is higher overall (56.7% vs 50.0%), but among completed responses qwen3 is 15/15 (100%) vs reweave 17/18 (94.4%). Reweave's overall lead comes from fewer truncations, not better completed-answer accuracy.
  - **GPQA:** reweave's raw 10-point drop is mostly truncation (15 vs 7). Among completed responses, reweave is slightly higher: 25/35 (71.4%) vs qwen3 30/43 (69.8%).
  - **MGSM:** truncation is negligible (0 vs 1); the small reweave drop is mostly genuine errors.
- IFEval has 10 truncated rows (8 empty); one truncated response already satisfied its sole repeat-prompt instruction and still passes the official checker.

## Main takeaway

Reweave retains capability fairly well (AIME/GPQA around baseline once truncation is considered; MGSM only slightly lower; IFEval 80% strict). It is fairly strong on memory QA (100% on eval) and tool use through the memory layer (≥ 90%), but very weak on abstention/missing-memory behavior (5% and 38.5%), poor on source attribution (56.5%), and recall is very good but still not perfect (mean token-overlap F1 0.918 across the 14 non-truncated rows). Memory summary is qualitative only and is intentionally not scored.

`token_f1` is token-overlap F1, not exact-match accuracy: it compares the token overlap between the generated recall and the gold text (precision = how much of the output matches gold, recall = how much of gold was reproduced, combined as their harmonic mean). Correct content with added preamble/formatting lowers precision, while missing or cut-off content lowers recall. The main remaining dips are conversation recall (0.794-0.833) from added preamble/formatting and partial reproduction in long memory recall, not empty or truncated outputs (0 rows).
