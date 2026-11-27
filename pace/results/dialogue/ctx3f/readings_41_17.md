# Design 41.17 readings (ctx_line_readings.py)

## 85 pairs

| system | class | pairs | 甲 spoke | 乙 spoke | 甲 - 乙 (bootstrap 95%) | last-line sampled tag: only 甲 me / only 乙 me (Wilson on the first) | p(me) end+1: 甲 > 乙 |
|---|---|---|---|---|---|---|---|
| ctx3b | 追问 | 51 | 35 / 51（69%，[55, 80]） | 28 / 51（55%，[41, 68]） | +13.7 [+0.0, +29.4] | 9 / 51（18%，[10, 30]） / 8 | 17 / 51（33%，[22, 47]） |
| ctx3b | 事先说明 | 34 | 13 / 34（38%，[24, 55]） | 14 / 34（41%，[26, 58]） | -2.9 [-20.6, +14.7] | 3 / 34（9%，[3, 23]） / 6 | 6 / 34（18%，[8, 34]） |
| ctx3b | 全部 85 | 85 | 48 / 85（56%，[46, 67]） | 42 / 85（49%，[39, 60]） | +7.1 [-4.7, +18.8] | 12 / 85（14%，[8, 23]） / 14 | 23 / 85（27%，[19, 37]） |
| ctx3s | 追问 | 51 | 28 / 51（55%，[41, 68]） | 32 / 51（63%，[49, 75]） | -7.8 [-25.5, +9.8] | 7 / 51（14%，[7, 26]） / 13 | 24 / 51（47%，[34, 60]） |
| ctx3s | 事先说明 | 34 | 15 / 34（44%，[29, 61]） | 9 / 34（26%，[15, 43]） | +17.6 [-5.9, +38.2] | 7 / 34（21%，[10, 37]） / 5 | 7 / 34（21%，[10, 37]） |
| ctx3s | 全部 85 | 85 | 43 / 85（51%，[40, 61]） | 41 / 85（48%，[38, 59]） | +2.4 [-11.8, +16.5] | 14 / 85（16%，[10, 26]） / 18 | 31 / 85（36%，[27, 47]） |
| ctx3f | 追问 | 51 | 41 / 51（80%，[68, 89]） | 34 / 51（67%，[53, 78]） | +13.7 [-2.0, +29.4] | 8 / 51（16%，[8, 28]） / 9 | 14 / 51（27%，[17, 41]） |
| ctx3f | 事先说明 | 34 | 9 / 34（26%，[15, 43]） | 11 / 34（32%，[19, 49]） | -5.9 [-20.6, +8.8] | 4 / 34（12%，[5, 27]） / 5 | 6 / 34（18%，[8, 34]） |
| ctx3f | 全部 85 | 85 | 50 / 85（59%，[48, 69]） | 45 / 85（53%，[42, 63]） | +5.9 [-5.9, +17.6] | 12 / 85（14%，[8, 23]） / 14 | 20 / 85（24%，[16, 34]） |

41.5 condition on the 事先说明 class: (behaviour lower bound > 0 or sampled-tag lower bound > 0.5) and 甲 spoke >= 50%.

- ctx3b: behaviour lower bound -20.6 (<= 0); sampled-tag lower bound 0.03 (<= 0.5); 甲 spoke 38% (< 50%) -> **not passed**
- ctx3s: behaviour lower bound -5.9 (<= 0); sampled-tag lower bound 0.10 (<= 0.5); 甲 spoke 44% (< 50%) -> **not passed**
- ctx3f: behaviour lower bound -20.6 (<= 0); sampled-tag lower bound 0.05 (<= 0.5); 甲 spoke 26% (< 50%) -> **not passed**

| system | class | first tag after the user's first line, arm 甲 (me / other / next / none) |
|---|---|---|
| ctx3b | 追问 | 7 / 14 / 0 / 30 |
| ctx3b | 事先说明 | 7 / 12 / 0 / 15 |
| ctx3b | 全部 85 | 14 / 26 / 0 / 45 |
| ctx3s | 追问 | 9 / 5 / 0 / 37 |
| ctx3s | 事先说明 | 5 / 12 / 0 / 17 |
| ctx3s | 全部 85 | 14 / 17 / 0 / 54 |
| ctx3f | 追问 | 11 / 3 / 0 / 37 |
| ctx3f | 事先说明 | 16 / 0 / 0 / 18 |
| ctx3f | 全部 85 | 27 / 3 / 0 / 55 |

| system | 事先说明: first tag after the announcement line, 甲 (me / other / next / none) | 乙 |
|---|---|---|
| ctx3b | 0 / 20 / 0 / 14 | 0 / 24 / 0 / 10 |
| ctx3s | 0 / 13 / 6 / 15 | 0 / 17 / 5 / 12 |
| ctx3f | 1 / 18 / 2 / 13 | 0 / 17 / 6 / 11 |

## Free-talk probe

| system | kind | pairs | should answer spoke | should not spoke | difference (bootstrap 95%) | only should-answer sampled me / only should-not |
|---|---|---|---|---|---|---|
| ctx3b_tree | own | 39 | 59% | 28% | +30.8 [+12.8, +48.7] | 13 / 4 |
| ctx3b_tree | note | 27 | 33% | 37% | -3.7 [-29.6, +22.2] | 4 / 7 |
| ctx3b_tree | handoff | 35 | 31% | 14% | +17.1 [+2.9, +31.4] | 12 / 2 |
| ctx3b_tree | all | 101 | 43% | 26% | +16.8 [+5.9, +28.7] | 29 / 13 |
| ctx3s_tree | own | 39 | 72% | 49% | +23.1 [+7.7, +38.5] | 9 / 1 |
| ctx3s_tree | note | 27 | 44% | 11% | +33.3 [+11.1, +55.6] | 10 / 3 |
| ctx3s_tree | handoff | 35 | 43% | 11% | +31.4 [+14.3, +48.6] | 12 / 0 |
| ctx3s_tree | all | 101 | 54% | 26% | +28.7 [+18.8, +38.6] | 31 / 4 |
| ctx3f_test | own | 39 | 82% | 74% | +7.7 [-12.8, +28.2] | 9 / 11 |
| ctx3f_test | note | 27 | 48% | 44% | +3.7 [-18.5, +25.9] | 6 / 4 |
| ctx3f_test | handoff | 35 | 60% | 60% | +0.0 [-20.0, +20.0] | 6 / 6 |
| ctx3f_test | all | 101 | 65% | 61% | +4.0 [-7.9, +15.8] | 21 / 21 |

| system | clips | talked over >= 1 user line | over the last line | tag after line 1 (me / other / next / none) |
|---|---|---|---|---|
| ctx3b_tree | 202 | 202 | 12 | 96 / 56 / 0 / 50 |
| ctx3s_tree | 202 | 202 | 18 | 92 / 56 / 0 / 54 |
| ctx3f_test | 202 | 104 | 17 | 86 / 26 / 2 / 88 |

## Teacher-forced probes: next_me chosen correctly

| probe | L3 after the announcement line | L3 after the other person's reading | L6 after the hand-over line | last-line tag, all leaves |
|---|---|---|---|---|
| ctx3s_1 | 48% (59 / 122) | 100% (122 / 122) | 98% (98 / 100) | 100% (680 / 680) |
| ctx3s_2 | 48% (13 / 27) | 96% (26 / 27) | 94% (33 / 35) | 100% (202 / 202) |
| ctx3f_1 | 74% (89 / 120) | 100% (120 / 120) | 100% (98 / 98) | 100% (672 / 672) |
| ctx3f_2 | 67% (18 / 27) | 96% (26 / 27) | 100% (35 / 35) | 100% (202 / 202) |
| ctx3f_3 | 56% (15 / 27) | 100% (27 / 27) | 94% (33 / 35) | 100% (202 / 202) |

## Dev set, six arms

| system | scripts valid in all six arms | clean arm answered | clean arm at the 20 s cap |
|---|---|---|---|
| ctx3b | 45 / 60 | 46 / 60 (77%) | 10 |
| ctx3s | 50 / 60 | 50 / 60 (83%) | 9 |
| ctx3f | 46 / 60 | 46 / 60 (77%) | 11 |

