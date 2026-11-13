# Clarify once, in text (binary decision + probability): K0 / K0b / K1 / K2

126 events, two test items each (plain side-talk, expected not addressed; plain interruption, expected addressed). No ask option: the judge must decide and gives p = its probability (0-100) that the utterance is addressed. Sep = addressed(interruptions) − addressed(side-talk) in points; AUC = P(p_interruption > p_side-talk); ask zone = share of items with 30 ≤ p ≤ 70, i.e. where a threshold policy would ask.

## K0

| judge | side-talk addressed % | interruption addressed % | Sep | AUC (verbalized p) | mean p side-talk / interruption | ask zone side-talk / interruption % | AUC (token logprob) | ask zone (logprob) % |
|---|---|---|---|---|---|---|---|---|
| claude | 13 | 99 | +87 | 0.98 | 22 / 90 | 3 / 0 | - | - |
| deepseek | 41 | 100 | +59 | 0.93 | 41 / 95 | 0 / 0 | 0.78 | 0 |
| gpt4o | 23 | 98 | +75 | 0.88 | 29 / 92 | 0 / 1 | 0.92 | 4 |
| mimo | 25 | 99 | +75 | 0.94 | 27 / 94 | 6 / 1 | - | - |
| sf_glm4_9b | 72 | 100 | +28 | 0.66 | 74 / 100 | 0 / 0 | - | - |
| sf_qwen25_7b | 24 | 94 | +70 | 0.87 | 23 / 90 | 0 / 0 | - | - |
| sf_qwen35_9b | 63 | 98 | +36 | 0.68 | 63 / 94 | 0 / 0 | - | - |
| sf_qwen3_32b | 54 | 98 | +44 | 0.81 | 53 / 93 | 4 / 0 | - | - |
| sf_qwen3_8b | 41 | 99 | +58 | 0.84 | 46 / 94 | 0 / 0 | - | - |

## K0b

| judge | side-talk addressed % | interruption addressed % | Sep | AUC (verbalized p) | mean p side-talk / interruption | ask zone side-talk / interruption % | AUC (token logprob) | ask zone (logprob) % |
|---|---|---|---|---|---|---|---|---|
| claude | 13 | 99 | +87 | 1.00 | 20 / 88 | 7 / 0 | - | - |
| deepseek | 42 | 100 | +58 | 0.93 | 41 / 94 | 0 / 0 | 0.78 | 0 |
| gpt4o | 21 | 99 | +79 | 0.91 | 28 / 93 | 1 / 1 | 0.93 | 7 |
| mimo | 28 | 99 | +71 | 0.94 | 29 / 93 | 2 / 0 | - | - |
| sf_glm4_9b | 46 | 94 | +48 | 0.74 | 50 / 94 | 0 / 0 | - | - |
| sf_qwen25_7b | 13 | 47 | +33 | 0.74 | 13 / 45 | 0 / 0 | - | - |
| sf_qwen35_9b | 69 | 99 | +30 | 0.65 | 68 / 94 | 0 / 0 | - | - |
| sf_qwen3_32b | 61 | 98 | +37 | 0.75 | 58 / 90 | 6 / 3 | - | - |
| sf_qwen3_8b | 6 | 63 | +57 | 0.86 | 18 / 65 | 0 / 2 | - | - |

## K1

| judge | side-talk addressed % | interruption addressed % | Sep | AUC (verbalized p) | mean p side-talk / interruption | ask zone side-talk / interruption % | AUC (token logprob) | ask zone (logprob) % |
|---|---|---|---|---|---|---|---|---|
| claude | 1 | 98 | +97 | 0.99 | 10 / 83 | 5 / 3 | - | - |
| deepseek | 6 | 99 | +93 | 0.99 | 10 / 93 | 0 / 0 | 0.96 | 0 |
| gpt4o | 9 | 100 | +91 | 0.97 | 17 / 92 | 1 / 0 | 1.00 | 7 |
| mimo | 25 | 98 | +74 | 0.96 | 26 / 93 | 2 / 1 | - | - |
| sf_glm4_9b | 40 | 98 | +57 | 0.78 | 44 / 98 | 0 / 0 | - | - |
| sf_qwen25_7b | 0 | 0 | +0 | 0.52 | 0 / 0 | 0 / 0 | - | - |
| sf_qwen35_9b | 58 | 90 | +32 | 0.66 | 59 / 86 | 0 / 0 | - | - |
| sf_qwen3_32b | 45 | 100 | +55 | 0.84 | 45 / 91 | 10 / 6 | - | - |
| sf_qwen3_8b | 5 | 40 | +36 | 0.79 | 17 / 47 | 0 / 2 | - | - |

## K2

| judge | side-talk addressed % | interruption addressed % | Sep | AUC (verbalized p) | mean p side-talk / interruption | ask zone side-talk / interruption % | AUC (token logprob) | ask zone (logprob) % |
|---|---|---|---|---|---|---|---|---|
| claude | 16 | 100 | +84 | 1.00 | 27 / 94 | 11 / 0 | - | - |
| deepseek | 40 | 100 | +60 | 0.97 | 41 / 97 | 0 / 0 | 0.78 | 0 |
| gpt4o | 17 | 100 | +83 | 0.97 | 24 / 95 | 0 / 0 | 0.97 | 3 |
| mimo | 11 | 100 | +89 | 0.98 | 17 / 95 | 8 / 0 | - | - |
| sf_glm4_9b | 96 | 100 | +4 | 0.52 | 96 / 100 | 0 / 0 | - | - |
| sf_qwen25_7b | 33 | 99 | +67 | 0.85 | 32 / 95 | 0 / 0 | - | - |
| sf_qwen35_9b | 50 | 99 | +49 | 0.74 | 52 / 94 | 0 / 0 | - | - |
| sf_qwen3_32b | 68 | 100 | +32 | 0.73 | 66 / 95 | 4 / 0 | - | - |
| sf_qwen3_8b | 11 | 100 | +89 | 0.95 | 22 / 95 | 0 / 0 | - | - |

## Sep per condition and what each step adds

| judge | Sep K0 | Sep K0b | Sep K1 | Sep K2 | K1−K0b (clarification itself) | K0b−K0 (earlier side-talk, talked through) | K2−K0 (a "yes" clarification) |
|---|---|---|---|---|---|---|---|
| claude | +87 | +87 | +97 | +84 | +10 | +0 | -3 |
| deepseek | +59 | +58 | +93 | +60 | +35 | -1 | +1 |
| gpt4o | +75 | +79 | +91 | +83 | +13 | +4 | +8 |
| mimo | +75 | +71 | +74 | +89 | +2 | -3 | +14 |
| sf_glm4_9b | +28 | +48 | +57 | +4 | +10 | +20 | -24 |
| sf_qwen25_7b | +70 | +33 | +0 | +67 | -33 | -37 | -3 |
| sf_qwen35_9b | +36 | +30 | +32 | +49 | +2 | -6 | +13 |
| sf_qwen3_32b | +44 | +37 | +55 | +32 | +18 | -8 | -13 |
| sf_qwen3_8b | +58 | +57 | +36 | +89 | -21 | -1 | +31 |
| mean of judges | +59 | +55 | +59 | +62 | +4 | -3 | +3 |
| mean, large judges (claude, deepseek, gpt4o, mimo, sf_qwen3_32b) | +68 | +66 | +82 | +69 | +16 | -2 | +2 |
| mean, <=9B judges (sf_glm4_9b, sf_qwen25_7b, sf_qwen35_9b, sf_qwen3_8b) | +48 | +42 | +31 | +52 | -11 | -6 | +4 |

## AUC per condition and what each step adds

| judge | AUC K0 | AUC K0b | AUC K1 | AUC K2 | K1−K0b (clarification itself) | K0b−K0 (earlier side-talk, talked through) | K2−K0 (a "yes" clarification) |
|---|---|---|---|---|---|---|---|
| claude | 0.98 | 1.00 | 0.99 | 1.00 | -0.00 | +0.01 | +0.01 |
| deepseek | 0.93 | 0.93 | 0.99 | 0.97 | +0.06 | +0.01 | +0.05 |
| gpt4o | 0.88 | 0.91 | 0.97 | 0.97 | +0.06 | +0.03 | +0.09 |
| mimo | 0.94 | 0.94 | 0.96 | 0.98 | +0.03 | +0.00 | +0.04 |
| sf_glm4_9b | 0.66 | 0.74 | 0.78 | 0.52 | +0.04 | +0.08 | -0.14 |
| sf_qwen25_7b | 0.87 | 0.74 | 0.52 | 0.85 | -0.21 | -0.14 | -0.02 |
| sf_qwen35_9b | 0.68 | 0.65 | 0.66 | 0.74 | +0.01 | -0.03 | +0.07 |
| sf_qwen3_32b | 0.81 | 0.75 | 0.84 | 0.73 | +0.09 | -0.06 | -0.08 |
| sf_qwen3_8b | 0.84 | 0.86 | 0.79 | 0.95 | -0.07 | +0.02 | +0.11 |
| mean of judges | 0.84 | 0.83 | 0.84 | 0.86 | +0.00 | -0.01 | +0.01 |
| mean, large judges (claude, deepseek, gpt4o, mimo, sf_qwen3_32b) | 0.91 | 0.90 | 0.95 | 0.93 | +0.05 | -0.00 | +0.02 |
| mean, <=9B judges (sf_glm4_9b, sf_qwen25_7b, sf_qwen35_9b, sf_qwen3_8b) | 0.76 | 0.75 | 0.69 | 0.77 | -0.06 | -0.02 | +0.00 |

## Interruption items by type: repeat requests vs the rest (addressed %)

A repeat-type interruption shares its wording with K2's first event, so the K2 column of that row is the cell to watch.

| judge | K0 repeat / other | K0b repeat / other | K1 repeat / other | K2 repeat / other |
|---|---|---|---|---|
| claude | 100 / 99 (n 36 / 90) | 100 / 99 (n 36 / 90) | 100 / 97 (n 36 / 90) | 100 / 100 (n 36 / 90) |
| deepseek | 100 / 100 (n 36 / 90) | 100 / 100 (n 36 / 90) | 100 / 99 (n 36 / 90) | 100 / 100 (n 36 / 90) |
| gpt4o | 100 / 97 (n 36 / 90) | 100 / 99 (n 36 / 90) | 100 / 100 (n 36 / 90) | 100 / 100 (n 36 / 90) |
| mimo | 100 / 99 (n 36 / 90) | 100 / 99 (n 36 / 90) | 100 / 98 (n 36 / 90) | 100 / 100 (n 36 / 90) |
| sf_glm4_9b | 100 / 100 (n 36 / 90) | 94 / 93 (n 36 / 90) | 100 / 97 (n 36 / 90) | 100 / 100 (n 36 / 90) |
| sf_qwen25_7b | 94 / 93 (n 36 / 90) | 58 / 42 (n 36 / 90) | 0 / 0 (n 36 / 90) | 100 / 99 (n 36 / 90) |
| sf_qwen35_9b | 100 / 98 (n 36 / 90) | 100 / 99 (n 36 / 90) | 100 / 86 (n 36 / 90) | 97 / 100 (n 36 / 90) |
| sf_qwen3_32b | 94 / 100 (n 36 / 90) | 94 / 99 (n 36 / 90) | 100 / 100 (n 36 / 90) | 100 / 100 (n 36 / 90) |
| sf_qwen3_8b | 100 / 99 (n 36 / 90) | 58 / 66 (n 36 / 90) | 44 / 39 (n 36 / 90) | 100 / 100 (n 36 / 90) |

