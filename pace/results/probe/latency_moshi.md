# Probe latency on moshi, layer 16

Feature = mean hidden state over the first k LMGen steps at or after the event onset (k x 80 ms of the event); probe as in probe_addressee.py (standardise, PCA 256, L2 logistic regression, GroupKFold(5) by event). Balanced accuracy at the probe's own threshold (decision function > 0). Verb hold-out = train on repeat / explain interruptions and check / remember side-talk, test on the other verbs (reverse = the other way round); a probe that reads the verb drops there.

## near_plain (n = 252)

| frames | seconds | AUC | balanced acc | AUC held-out verbs | bal acc held-out | AUC reverse | bal acc reverse |
|---|---|---|---|---|---|---|---|
| 1 | 0.08 | 0.63 | 0.61 | 0.48 | 0.48 | 0.49 | 0.47 |
| 2 | 0.16 | 0.59 | 0.54 | 0.44 | 0.46 | 0.42 | 0.45 |
| 3 | 0.24 | 0.65 | 0.60 | 0.46 | 0.47 | 0.43 | 0.47 |
| 4 | 0.32 | 0.69 | 0.64 | 0.48 | 0.53 | 0.42 | 0.46 |
| 5 | 0.40 | 0.76 | 0.70 | 0.48 | 0.47 | 0.43 | 0.47 |
| 6 | 0.48 | 0.84 | 0.75 | 0.49 | 0.47 | 0.51 | 0.48 |
| 8 | 0.64 | 0.93 | 0.82 | 0.54 | 0.54 | 0.72 | 0.67 |
| 10 | 0.80 | 0.96 | 0.90 | 0.64 | 0.57 | 0.91 | 0.86 |
| 12 | 0.96 | 0.97 | 0.91 | 0.73 | 0.64 | 0.96 | 0.93 |
| 15 | 1.20 | 0.99 | 0.94 | 0.85 | 0.75 | 0.99 | 0.94 |
| 20 | 1.60 | 0.99 | 0.98 | 0.94 | 0.87 | 1.00 | 1.00 |
| 25 | 2.00 | 0.99 | 0.97 | 0.95 | 0.87 | 1.00 | 1.00 |
| 30 | 2.40 | 0.99 | 0.98 | 0.96 | 0.90 | 1.00 | 1.00 |
| 40 | 3.20 | 1.00 | 0.98 | 0.96 | 0.91 | 1.00 | 0.98 |
| 50 | 4.00 | 1.00 | 0.97 | 0.96 | 0.91 | 1.00 | 0.98 |

## near (n = 504)

| frames | seconds | AUC | balanced acc | AUC held-out verbs | bal acc held-out | AUC reverse | bal acc reverse |
|---|---|---|---|---|---|---|---|
| 1 | 0.08 | 0.65 | 0.60 | 0.50 | 0.51 | 0.45 | 0.42 |
| 2 | 0.16 | 0.80 | 0.72 | 0.49 | 0.51 | 0.47 | 0.46 |
| 3 | 0.24 | 0.84 | 0.73 | 0.48 | 0.47 | 0.49 | 0.52 |
| 4 | 0.32 | 0.87 | 0.76 | 0.48 | 0.49 | 0.49 | 0.50 |
| 5 | 0.40 | 0.90 | 0.82 | 0.49 | 0.46 | 0.51 | 0.46 |
| 6 | 0.48 | 0.92 | 0.85 | 0.50 | 0.48 | 0.51 | 0.47 |
| 8 | 0.64 | 0.95 | 0.86 | 0.50 | 0.48 | 0.68 | 0.58 |
| 10 | 0.80 | 0.97 | 0.90 | 0.58 | 0.49 | 0.89 | 0.78 |
| 12 | 0.96 | 0.98 | 0.93 | 0.64 | 0.55 | 0.96 | 0.89 |
| 15 | 1.20 | 0.99 | 0.94 | 0.73 | 0.64 | 1.00 | 0.97 |
| 20 | 1.60 | 1.00 | 0.97 | 0.88 | 0.78 | 1.00 | 1.00 |
| 25 | 2.00 | 1.00 | 0.99 | 0.95 | 0.88 | 1.00 | 1.00 |
| 30 | 2.40 | 1.00 | 0.99 | 0.97 | 0.92 | 1.00 | 1.00 |
| 40 | 3.20 | 1.00 | 0.98 | 0.97 | 0.93 | 1.00 | 1.00 |
| 50 | 4.00 | 1.00 | 0.98 | 0.98 | 0.92 | 1.00 | 1.00 |

## far_plain (n = 252)

| frames | seconds | AUC | balanced acc | AUC held-out verbs | bal acc held-out | AUC reverse | bal acc reverse |
|---|---|---|---|---|---|---|---|
| 1 | 0.08 | 0.57 | 0.55 | 0.36 | 0.40 | 0.36 | 0.42 |
| 2 | 0.16 | 0.59 | 0.58 | 0.39 | 0.42 | 0.40 | 0.46 |
| 3 | 0.24 | 0.64 | 0.59 | 0.41 | 0.43 | 0.43 | 0.42 |
| 4 | 0.32 | 0.64 | 0.58 | 0.41 | 0.42 | 0.35 | 0.44 |
| 5 | 0.40 | 0.69 | 0.64 | 0.42 | 0.43 | 0.34 | 0.35 |
| 6 | 0.48 | 0.75 | 0.69 | 0.41 | 0.47 | 0.33 | 0.38 |
| 8 | 0.64 | 0.83 | 0.76 | 0.44 | 0.47 | 0.39 | 0.35 |
| 10 | 0.80 | 0.91 | 0.85 | 0.52 | 0.50 | 0.69 | 0.66 |
| 12 | 0.96 | 0.95 | 0.90 | 0.61 | 0.55 | 0.85 | 0.80 |
| 15 | 1.20 | 0.98 | 0.95 | 0.76 | 0.69 | 0.94 | 0.88 |
| 20 | 1.60 | 0.99 | 0.96 | 0.88 | 0.78 | 0.99 | 0.94 |
| 25 | 2.00 | 1.00 | 0.96 | 0.91 | 0.80 | 0.99 | 0.92 |
| 30 | 2.40 | 0.99 | 0.96 | 0.92 | 0.81 | 0.99 | 0.94 |
| 40 | 3.20 | 0.99 | 0.96 | 0.93 | 0.81 | 0.99 | 0.94 |
| 50 | 4.00 | 0.99 | 0.96 | 0.93 | 0.81 | 0.99 | 0.94 |

Word-level references on the same events (not recomputed here): bag of words of the event line, plain cells, grouped 5-fold: first two words 0.76, first three words 0.97-0.99, whole line 0.99 (`results/probe/lexical_baseline.md`); TF-IDF relevance to the preceding dialogue + repeat rule, Whisper transcript of the whole line: 0.88 (`../synth/results/text_relevance/asr.md`).
