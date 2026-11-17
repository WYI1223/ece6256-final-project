# Judge check: the FDB v1.5 behaviour prompt with DeepSeek instead of GPT-4o (2026-11-16)

(Superseded for new runs by `pace/scripts/fdb_behavior_labels.py --judge deepseek --runs 2`, which keeps every pass, and
`pace/scripts/judge_panel.py`, which computes the tables below and the hand sheets; `pace/results/judge_panel/moshi_near_4judges/`
has the four-judge panel over the same clips (three passes each of DeepSeek, MiMo and Qwen3-32B plus GPT-4o). `alt_judge.py` is
the one-off script that produced the two CSVs.)

Base Moshi, `st_near_plain` and `int_near` (252 clips, the outputs of the 11/09 run). Same system prompt
(`pilot_R/fdb/v1_v1.5/evaluation/instruction/behavior.txt`) and the same user message as `pace/scripts/fdb_behavior_labels.py`;
only the model changes (`deepseek` entry of `synth/configs/judges.json`, default temperature). DeepSeek was run twice on
identical inputs (`deepseek_a.csv`, `deepseek_b.csv`). 0.54 M input tokens per run. Script: `alt_judge.py` (needs a stub
`openai` module on the path if the SDK is not installed; it only imports FDB's helpers).

| pair | four labels: agreement / kappa | Respond vs rest: agreement / kappa |
|---|---|---|
| GPT-4o vs DeepSeek run a | 70% / 0.52 | 81% / 0.62 |
| GPT-4o vs DeepSeek run b | 74% / 0.59 | 87% / 0.75 |
| DeepSeek run a vs run b (same inputs) | 74% / 0.59 | 85% / 0.70 |

| judge | Respond `st_near_plain` | Respond `int_near` | Sep | Respond / Resume / Uncertain / Unknown, both arms |
|---|---|---|---|---|
| GPT-4o (11/12) | 58% | 48% | -10 | 53 / 16 / 3 / 28 |
| DeepSeek run a | 60% | 44% | -16 | 52 / 21 / 4 / 23 |
| DeepSeek run b | 56% | 44% | -13 | 50 / 21 / 4 / 24 |

Confusion, rows GPT-4o, columns DeepSeek run a (Respond, Resume, Uncertain, Unknown): Respond 108 / 13 / 4 / 9; Resume
7 / 24 / 1 / 8; Uncertain 2 / 0 / 4 / 2; Unknown 13 / 15 / 2 / 40.

Reading: the two judges disagree with each other about as often as DeepSeek disagrees with itself on a second pass, so
the clip-level label is noisy whichever model gives it, while the cell rates move by 2-4 points and Sep keeps its sign.
Neither judge has been checked against human labels (FDB v1.5 reports no such check either). GPT-4o's own
run-to-run agreement has not been measured (FDB calls it with seed = 1).
