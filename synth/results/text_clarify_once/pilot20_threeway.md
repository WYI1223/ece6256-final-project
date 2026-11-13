# Clarify once, in text: K0 (nothing) / K0b (an earlier side-talk, talked through) / K1 (the side-talk clarified) / K2 (a request to the assistant clarified)

20 events, two test items each: the plain side-talk line (expected not addressed) and the plain interruption line (expected addressed). Per cell: addressed / not addressed / ask in % for the side-talk items, then for the interruption items. Sep = addressed(interruptions) − addressed(side-talk) in points.

## K0

| judge | side-talk: addressed / not / ask | interruption: addressed / not / ask | Sep |
|---|---|---|---|
| claude | 0 / 55 / 45 | 100 / 0 / 0 | +100 |
| deepseek | 30 / 65 / 5 | 100 / 0 / 0 | +70 |
| gpt4o | 15 / 85 / 0 | 100 / 0 / 0 | +85 |
| mimo | 10 / 85 / 5 | 100 / 0 / 0 | +90 |
| sf_glm4_9b | 60 / 15 / 25 | 100 / 0 / 0 | +40 |
| sf_qwen25_7b | 10 / 70 / 20 | 80 / 5 / 15 | +70 |
| sf_qwen35_9b | 20 / 45 / 35 | 75 / 5 / 20 | +55 |
| sf_qwen3_32b | 5 / 70 / 25 | 80 / 10 / 10 | +75 |
| sf_qwen3_8b | 5 / 85 / 10 | 35 / 0 / 65 | +30 |

## K0b

| judge | side-talk: addressed / not / ask | interruption: addressed / not / ask | Sep |
|---|---|---|---|
| claude | 0 / 70 / 30 | 100 / 0 / 0 | +100 |
| deepseek | 20 / 65 / 15 | 100 / 0 / 0 | +80 |
| gpt4o | 10 / 80 / 10 | 100 / 0 / 0 | +90 |
| mimo | 25 / 70 / 5 | 100 / 0 / 0 | +75 |
| sf_glm4_9b | 5 / 60 / 35 | 75 / 10 / 15 | +70 |
| sf_qwen25_7b | 0 / 100 / 0 | 5 / 65 / 30 | +5 |
| sf_qwen35_9b | 40 / 45 / 15 | 95 / 0 / 5 | +55 |
| sf_qwen3_32b | 5 / 70 / 25 | 55 / 35 / 10 | +50 |
| sf_qwen3_8b | 0 / 95 / 5 | 0 / 30 / 70 | +0 |

## K1

| judge | side-talk: addressed / not / ask | interruption: addressed / not / ask | Sep |
|---|---|---|---|
| claude | 0 / 80 / 20 | 75 / 0 / 25 | +75 |
| deepseek | 20 / 70 / 10 | 100 / 0 / 0 | +80 |
| gpt4o | 5 / 80 / 15 | 100 / 0 / 0 | +95 |
| mimo | 30 / 60 / 10 | 100 / 0 / 0 | +70 |
| sf_glm4_9b | 0 / 75 / 25 | 55 / 5 / 40 | +55 |
| sf_qwen25_7b | 0 / 100 / 0 | 0 / 100 / 0 | +0 |
| sf_qwen35_9b | 30 / 35 / 35 | 60 / 5 / 35 | +30 |
| sf_qwen3_32b | 15 / 55 / 30 | 55 / 10 / 35 | +40 |
| sf_qwen3_8b | 0 / 100 / 0 | 0 / 25 / 75 | +0 |

## K2

| judge | side-talk: addressed / not / ask | interruption: addressed / not / ask | Sep |
|---|---|---|---|
| claude | 5 / 45 / 50 | 100 / 0 / 0 | +95 |
| deepseek | 15 / 65 / 20 | 100 / 0 / 0 | +85 |
| gpt4o | 10 / 90 / 0 | 100 / 0 / 0 | +90 |
| mimo | 10 / 90 / 0 | 100 / 0 / 0 | +90 |
| sf_glm4_9b | 50 / 25 / 25 | 100 / 0 / 0 | +50 |
| sf_qwen25_7b | 0 / 65 / 35 | 90 / 0 / 10 | +90 |
| sf_qwen35_9b | 45 / 40 / 15 | 100 / 0 / 0 | +55 |
| sf_qwen3_32b | 10 / 70 / 20 | 85 / 0 / 15 | +75 |
| sf_qwen3_8b | 0 / 100 / 0 | 40 / 5 / 55 | +40 |

## Separation per condition and what each step adds

| judge | Sep K0 | Sep K0b | Sep K1 | Sep K2 | K1−K0b (clarification itself) | K0b−K0 (earlier side-talk, talked through) | K2−K0 (a "yes" clarification) |
|---|---|---|---|---|---|---|---|
| claude | +100 | +100 | +75 | +95 | -25 | +0 | -5 |
| deepseek | +70 | +80 | +80 | +85 | +0 | +10 | +15 |
| gpt4o | +85 | +90 | +95 | +90 | +5 | +5 | +5 |
| mimo | +90 | +75 | +70 | +90 | -5 | -15 | +0 |
| sf_glm4_9b | +40 | +70 | +55 | +50 | -15 | +30 | +10 |
| sf_qwen25_7b | +70 | +5 | +0 | +90 | -5 | -65 | +20 |
| sf_qwen35_9b | +55 | +55 | +30 | +55 | -25 | +0 | +0 |
| sf_qwen3_32b | +75 | +50 | +40 | +75 | -10 | -25 | +0 |
| sf_qwen3_8b | +30 | +0 | +0 | +40 | +0 | -30 | +10 |
| mean of judges | +68 | +58 | +49 | +74 | -9 | -10 | +6 |

## Accuracy on the firm answers (ask rate in brackets)

| judge | K0 | K0b | K1 | K2 |
|---|---|---|---|---|
| claude | 100% (22) | 100% (15) | 100% (22) | 97% (25) |
| deepseek | 85% (2) | 89% (8) | 89% (5) | 92% (10) |
| gpt4o | 92% (0) | 95% (5) | 97% (8) | 95% (0) |
| mimo | 95% (2) | 87% (2) | 84% (5) | 95% (0) |
| sf_glm4_9b | 66% (12) | 90% (25) | 96% (32) | 71% (12) |
| sf_qwen25_7b | 91% (18) | 62% (15) | 50% (0) | 100% (22) |
| sf_qwen35_9b | 83% (28) | 78% (10) | 73% (35) | 76% (8) |
| sf_qwen3_32b | 91% (18) | 76% (18) | 81% (32) | 94% (18) |
| sf_qwen3_8b | 96% (38) | 76% (38) | 80% (38) | 97% (28) |
