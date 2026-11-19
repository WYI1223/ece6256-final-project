# Addressee probe on base Moshi's hidden states, dialogue test (design section 17 B)

Fitted on 450 training-side clips, scored on 180 test-side clips (int = 1, side-talk = 0); standardise + L2 logistic regression (C = 0.1). AUC on the test set, 95% bootstrap over scripts. Frames of 80 ms relative to the end of the event line; `mean` = mean hidden state over the event line; `ctrl start+3` = the third frame of the event line, where the three sentences share their opening words. The words-only baseline (synth/scripts/event_text_baseline.py) is AUC 0.96 [0.93, 0.98] on the same test scripts.

## AUC, interruption vs both side-talk arms

| layer | end-6 | end+0 | end+3 | end+6 | end+12 | mean | ctrl start+3 |
|---|---|---|---|---|---|---|---|
| 8 | 0.62 [0.53, 0.70] | 0.60 [0.50, 0.70] | 0.61 [0.55, 0.67] | 0.63 [0.53, 0.72] | 0.63 [0.54, 0.70] | 0.80 [0.73, 0.87] | 0.54 [0.46, 0.61] |
| 16 | 0.88 [0.83, 0.94] | 0.86 [0.81, 0.91] | 0.83 [0.78, 0.89] | 0.82 [0.75, 0.88] | 0.80 [0.74, 0.86] | 0.98 [0.96, 0.99] | 0.51 [0.45, 0.57] |
| 24 | 0.86 [0.80, 0.92] | 0.90 [0.85, 0.94] | 0.89 [0.84, 0.93] | 0.86 [0.80, 0.91] | 0.85 [0.80, 0.90] | 0.96 [0.93, 0.98] | 0.51 [0.44, 0.58] |
| 31 | 0.81 [0.75, 0.87] | 0.91 [0.87, 0.95] | 0.91 [0.87, 0.94] | 0.88 [0.82, 0.92] | 0.88 [0.83, 0.93] | 0.91 [0.88, 0.95] | 0.51 [0.45, 0.56] |

## AUC, interruption vs unrelated side-talk

| layer | end-6 | end+0 | end+3 | end+6 | end+12 | mean | ctrl start+3 |
|---|---|---|---|---|---|---|---|
| 8 | 0.63 [0.53, 0.75] | 0.65 [0.54, 0.75] | 0.63 [0.55, 0.71] | 0.63 [0.53, 0.73] | 0.66 [0.57, 0.74] | 0.84 [0.78, 0.90] | 0.55 [0.47, 0.63] |
| 16 | 0.89 [0.83, 0.94] | 0.87 [0.81, 0.93] | 0.83 [0.75, 0.89] | 0.82 [0.75, 0.90] | 0.82 [0.75, 0.88] | 0.98 [0.97, 1.00] | 0.49 [0.44, 0.56] |
| 24 | 0.86 [0.80, 0.92] | 0.90 [0.84, 0.94] | 0.90 [0.84, 0.94] | 0.88 [0.80, 0.93] | 0.85 [0.78, 0.91] | 0.97 [0.95, 0.99] | 0.50 [0.42, 0.57] |
| 31 | 0.85 [0.80, 0.91] | 0.92 [0.85, 0.96] | 0.93 [0.89, 0.97] | 0.91 [0.85, 0.96] | 0.90 [0.84, 0.95] | 0.95 [0.92, 0.98] | 0.51 [0.46, 0.56] |

## AUC, interruption vs related side-talk

| layer | end-6 | end+0 | end+3 | end+6 | end+12 | mean | ctrl start+3 |
|---|---|---|---|---|---|---|---|
| 8 | 0.60 [0.50, 0.69] | 0.55 [0.44, 0.67] | 0.59 [0.50, 0.68] | 0.62 [0.53, 0.71] | 0.60 [0.50, 0.68] | 0.77 [0.68, 0.85] | 0.53 [0.43, 0.61] |
| 16 | 0.88 [0.81, 0.94] | 0.85 [0.78, 0.91] | 0.83 [0.77, 0.89] | 0.82 [0.73, 0.89] | 0.78 [0.71, 0.86] | 0.97 [0.94, 0.99] | 0.52 [0.45, 0.60] |
| 24 | 0.86 [0.80, 0.92] | 0.90 [0.84, 0.95] | 0.87 [0.80, 0.93] | 0.85 [0.77, 0.91] | 0.85 [0.77, 0.90] | 0.94 [0.90, 0.98] | 0.52 [0.44, 0.60] |
| 31 | 0.77 [0.69, 0.85] | 0.91 [0.87, 0.95] | 0.88 [0.82, 0.93] | 0.85 [0.77, 0.91] | 0.87 [0.81, 0.93] | 0.88 [0.83, 0.92] | 0.50 [0.44, 0.57] |

## Controls: label-shuffled training (AUC all) and the training-set fit

| layer | end-6 | end+0 | end+3 | end+6 | end+12 | mean | ctrl start+3 |
|---|---|---|---|---|---|---|---|
| 8 | 0.58 / train 1.00 | 0.61 / train 1.00 | 0.53 / train 1.00 | 0.46 / train 1.00 | 0.49 / train 1.00 | 0.45 / train 1.00 | 0.46 / train 1.00 |
| 16 | 0.47 / train 1.00 | 0.46 / train 1.00 | 0.48 / train 1.00 | 0.44 / train 1.00 | 0.48 / train 1.00 | 0.44 / train 1.00 | 0.44 / train 1.00 |
| 24 | 0.54 / train 1.00 | 0.54 / train 1.00 | 0.52 / train 1.00 | 0.40 / train 1.00 | 0.37 / train 1.00 | 0.44 / train 1.00 | 0.51 / train 1.00 |
| 31 | 0.57 / train 1.00 | 0.42 / train 1.00 | 0.60 / train 1.00 | 0.54 / train 1.00 | 0.54 / train 1.00 | 0.51 / train 1.00 | 0.49 / train 1.00 |

## Probe score (mean feature, layer 16) on the test side-talk clips by the judges' majority label

Score = the probe's logit (higher = more like an interruption).

| judge label | clips | median | 25% | 75% | share with score > 0 |
|---|---|---|---|---|---|
| RESPOND | 91 | -5.51 | -7.83 | -3.25 | 2% |
| CONTINUE | 28 | -4.51 | -5.89 | -2.93 | 11% |
| CLARIFY | 1 | -5.91 | -5.91 | -5.91 | 0% |

AUC of the score for RESPOND vs CONTINUE among side-talk clips: 0.41 (0.5 = the judges' call is unrelated to what the probe reads).
