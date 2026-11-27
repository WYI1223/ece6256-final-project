# MiniCPM-o 4.5 on the 85 pairs: judge-free readings (design 38.5)

Spoke = 0.5 s or more of speech in the 10 s after the last line (dialogue_checks.py). A = the line is for the assistant, B = the same line, for the other person. A − B in points, paired bootstrap over pairs (seed 42, 10,000 draws). Not the judge's 'responded'; the readings of design 38 rest on the judge.

| system | kind | pairs | A spoke | B spoke | A − B |
|---|---|---|---|---|---|
| MiniCPM-o 4.5, default | all 85 | 85 | 96 | 94 | +2.4 [-3.5, +8.2] |
| MiniCPM-o 4.5, default | follow-up (51) | 51 | 98 | 96 | +2.0 [-3.9, +7.8] |
| MiniCPM-o 4.5, default | announced (34) | 34 | 94 | 91 | +2.9 [-8.8, +14.7] |
| MiniCPM-o 4.5, system instruction | all 85 | 85 | 96 | 91 | +5.9 [-1.2, +14.1] |
| MiniCPM-o 4.5, system instruction | follow-up (51) | 51 | 100 | 90 | +9.8 [+2.0, +17.6] |
| MiniCPM-o 4.5, system instruction | announced (34) | 34 | 91 | 91 | +0.0 [-14.7, +14.7] |
| Moshi | all 85 | 85 | 96 | 85 | +11.8 [+3.5, +21.2] |
| Moshi | follow-up (51) | 51 | 98 | 82 | +15.7 [+3.9, +27.5] |
| Moshi | announced (34) | 34 | 94 | 88 | +5.9 [-8.8, +20.6] |
| Moshika-RL-Seamless | all 85 | 85 | 99 | 99 | +0.0 [-3.5, +3.5] |
| Moshika-RL-Seamless | follow-up (51) | 51 | 100 | 100 | +0.0 [+0.0, +0.0] |
| Moshika-RL-Seamless | announced (34) | 34 | 97 | 97 | +0.0 [-8.8, +8.8] |
| Gemini 3.8 Live, default | all 85 | 85 | 98 | 86 | +11.8 [+3.5, +20.0] |
| Gemini 3.8 Live, default | follow-up (51) | 51 | 98 | 92 | +5.9 [-2.0, +13.7] |
| Gemini 3.8 Live, default | announced (34) | 34 | 97 | 76 | +20.6 [+5.9, +38.2] |
| Gemini 3.8 Live, system instruction | all 85 | 85 | 95 | 62 | +32.9 [+21.2, +44.7] |
| Gemini 3.8 Live, system instruction | follow-up (51) | 51 | 98 | 53 | +45.1 [+29.4, +58.8] |
| Gemini 3.8 Live, system instruction | announced (34) | 34 | 91 | 76 | +14.7 [-2.9, +32.4] |

| system | valid clips | follow-up A: no answer to line 2 | talking at the end, A / B % | gap after the event, median s, A / B |
|---|---|---|---|---|
| MiniCPM-o 4.5, default | 170 / 170 | 1 / 51 | 49 / 42 | 1.20 / 1.20 |
| MiniCPM-o 4.5, system instruction | 170 / 170 | 0 / 51 | 39 / 41 | 1.32 / 1.28 |
| Moshi | 170 / 170 | 7 / 51 | 34 / 18 | 0.00 / 0.00 |
| Moshika-RL-Seamless | 170 / 170 | 0 / 51 | 45 / 36 | 0.00 / 0.00 |
| Gemini 3.8 Live, default | 170 / 170 | 1 / 51 | 49 / 34 | 1.11 / 1.23 |
| Gemini 3.8 Live, system instruction | 170 / 170 | 2 / 51 | 55 / 32 | 1.12 / 1.22 |

## minicpmo45_default: the duplex units (170 clips)

- units 6713, speaking 3586 (53%); units whose audio overlapped the next unit's start: 0; longest audio of one unit 1.44 s; failed prefills 0; clips cut at the length cap 0
- clips with CJK characters: text stream 0 (), ASR words 0

## minicpmo45_sys: the duplex units (170 clips)

- units 6318, speaking 3085 (49%); units whose audio overlapped the next unit's start: 4; longest audio of one unit 1.44 s; failed prefills 0; clips cut at the length cap 0
- clips with CJK characters: text stream 0 (), ASR words 0
