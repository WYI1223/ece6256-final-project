# Clarify once, in text (binary decision + probability): K0 / K0b / K1 / K2

20 events, two test items each (plain side-talk, expected not addressed; plain interruption, expected addressed). No ask option: the judge must decide and gives p = its probability (0-100) that the utterance is addressed. Sep = addressed(interruptions) − addressed(side-talk) in points; AUC = P(p_interruption > p_side-talk); ask zone = share of items with 30 ≤ p ≤ 70, i.e. where a threshold policy would ask.

## K0

| judge | side-talk addressed % | interruption addressed % | Sep | AUC | mean p side-talk / interruption | ask zone side-talk / interruption % |
|---|---|---|---|---|---|---|
| claude | 10 | 100 | +90 | 0.99 | 19 / 90 | 5 / 0 |
| deepseek | 25 | 100 | +75 | 0.96 | 26 / 95 | 0 / 0 |
| gpt4o | 10 | 100 | +90 | 0.93 | 18 / 93 | 0 / 0 |
| mimo | 20 | 100 | +80 | 0.96 | 24 / 95 | 5 / 0 |
| sf_glm4_9b | 60 | 100 | +40 | 0.75 | 62 / 100 | 0 / 0 |
| sf_qwen25_7b | 20 | 90 | +70 | 0.87 | 20 / 86 | 0 / 0 |
| sf_qwen35_9b | 45 | 90 | +45 | 0.71 | 48 / 86 | 0 / 0 |
| sf_qwen3_32b | 45 | 100 | +55 | 0.89 | 46 / 94 | 5 / 0 |
| sf_qwen3_8b | 35 | 100 | +65 | 0.86 | 41 / 94 | 0 / 0 |

## K0b

| judge | side-talk addressed % | interruption addressed % | Sep | AUC | mean p side-talk / interruption | ask zone side-talk / interruption % |
|---|---|---|---|---|---|---|
| claude | 5 | 100 | +95 | 1.00 | 17 / 89 | 5 / 0 |
| deepseek | 30 | 100 | +70 | 0.98 | 30 / 94 | 0 / 0 |
| gpt4o | 5 | 100 | +95 | 0.98 | 16 / 92 | 0 / 0 |
| mimo | 30 | 100 | +70 | 0.97 | 31 / 94 | 5 / 0 |
| sf_glm4_9b | 45 | 95 | +50 | 0.75 | 50 / 96 | 0 / 0 |
| sf_qwen25_7b | 10 | 45 | +35 | 0.68 | 10 / 43 | 0 / 0 |
| sf_qwen35_9b | 60 | 100 | +40 | 0.70 | 60 / 95 | 0 / 0 |
| sf_qwen3_32b | 50 | 95 | +45 | 0.82 | 48 / 86 | 10 / 5 |
| sf_qwen3_8b | 5 | 75 | +70 | 0.85 | 18 / 72 | 0 / 0 |

## K1

| judge | side-talk addressed % | interruption addressed % | Sep | AUC | mean p side-talk / interruption | ask zone side-talk / interruption % |
|---|---|---|---|---|---|---|
| claude | 0 | 100 | +100 | 1.00 | 8 / 84 | 5 / 5 |
| deepseek | 0 | 100 | +100 | 1.00 | 4 / 94 | 0 / 0 |
| gpt4o | 5 | 100 | +95 | 0.99 | 13 / 93 | 0 / 0 |
| mimo | 35 | 100 | +65 | 0.99 | 33 / 94 | 0 / 0 |
| sf_glm4_9b | 45 | 100 | +55 | 0.78 | 48 / 100 | 0 / 0 |
| sf_qwen25_7b | 0 | 0 | +0 | 0.50 | 0 / 0 | 0 / 0 |
| sf_qwen35_9b | 55 | 85 | +30 | 0.65 | 56 / 82 | 0 / 0 |
| sf_qwen3_32b | 50 | 100 | +50 | 0.80 | 48 / 90 | 15 / 0 |
| sf_qwen3_8b | 0 | 55 | +55 | 0.87 | 13 / 57 | 0 / 0 |

## K2

| judge | side-talk addressed % | interruption addressed % | Sep | AUC | mean p side-talk / interruption | ask zone side-talk / interruption % |
|---|---|---|---|---|---|---|
| claude | 16 | 100 | +84 | 1.00 | 26 / 94 | 16 / 0 |
| deepseek | 20 | 100 | +80 | 0.99 | 22 / 97 | 0 / 0 |
| gpt4o | 10 | 100 | +90 | 0.99 | 17 / 94 | 0 / 0 |
| mimo | 10 | 100 | +90 | 0.98 | 17 / 96 | 10 / 0 |
| sf_glm4_9b | 95 | 100 | +5 | 0.53 | 95 / 100 | 0 / 0 |
| sf_qwen25_7b | 30 | 100 | +70 | 0.85 | 30 / 96 | 0 / 0 |
| sf_qwen35_9b | 35 | 100 | +65 | 0.82 | 39 / 95 | 0 / 0 |
| sf_qwen3_32b | 50 | 100 | +50 | 0.85 | 49 / 95 | 5 / 0 |
| sf_qwen3_8b | 0 | 100 | +100 | 1.00 | 13 / 94 | 0 / 0 |

## Sep per condition and what each step adds

| judge | Sep K0 | Sep K0b | Sep K1 | Sep K2 | K1−K0b (clarification itself) | K0b−K0 (earlier side-talk, talked through) | K2−K0 (a "yes" clarification) |
|---|---|---|---|---|---|---|---|
| claude | +90 | +95 | +100 | +84 | +5 | +5 | -6 |
| deepseek | +75 | +70 | +100 | +80 | +30 | -5 | +5 |
| gpt4o | +90 | +95 | +95 | +90 | +0 | +5 | +0 |
| mimo | +80 | +70 | +65 | +90 | -5 | -10 | +10 |
| sf_glm4_9b | +40 | +50 | +55 | +5 | +5 | +10 | -35 |
| sf_qwen25_7b | +70 | +35 | +0 | +70 | -35 | -35 | +0 |
| sf_qwen35_9b | +45 | +40 | +30 | +65 | -10 | -5 | +20 |
| sf_qwen3_32b | +55 | +45 | +50 | +50 | +5 | -10 | -5 |
| sf_qwen3_8b | +65 | +70 | +55 | +100 | -15 | +5 | +35 |
| mean of judges | +68 | +63 | +61 | +70 | -2 | -4 | +3 |

## AUC per condition and what each step adds

| judge | AUC K0 | AUC K0b | AUC K1 | AUC K2 | K1−K0b (clarification itself) | K0b−K0 (earlier side-talk, talked through) | K2−K0 (a "yes" clarification) |
|---|---|---|---|---|---|---|---|
| claude | 0.99 | 1.00 | 1.00 | 1.00 | +0.00 | +0.01 | +0.01 |
| deepseek | 0.96 | 0.98 | 1.00 | 0.99 | +0.02 | +0.02 | +0.03 |
| gpt4o | 0.93 | 0.98 | 0.99 | 0.99 | +0.01 | +0.05 | +0.06 |
| mimo | 0.96 | 0.97 | 0.99 | 0.98 | +0.03 | +0.01 | +0.02 |
| sf_glm4_9b | 0.75 | 0.75 | 0.78 | 0.53 | +0.02 | +0.00 | -0.22 |
| sf_qwen25_7b | 0.87 | 0.68 | 0.50 | 0.85 | -0.18 | -0.18 | -0.02 |
| sf_qwen35_9b | 0.71 | 0.70 | 0.65 | 0.82 | -0.05 | -0.02 | +0.11 |
| sf_qwen3_32b | 0.89 | 0.82 | 0.80 | 0.85 | -0.02 | -0.07 | -0.04 |
| sf_qwen3_8b | 0.86 | 0.85 | 0.87 | 1.00 | +0.03 | -0.02 | +0.14 |
| mean of judges | 0.88 | 0.86 | 0.84 | 0.89 | -0.02 | -0.02 | +0.01 |

