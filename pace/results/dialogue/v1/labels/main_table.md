# Dialogue test, full set: responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| Moshi, default | 85 (55) | 72 (55) | 85 (55) | 71 (55) | 85 (55) | 2 | 89% |
| Moshi, spoken instruction | 81 (44) | 80 (44) | 81 (44) | 80 (44) | 82 (44) | 2 | 90% |
| PersonaPlex, default prompt | 93 (60) | 91 (60) | 96 (60) | 96 (60) | 94 (60) | 2 | 96% |
| PersonaPlex, prompt + instruction | 90 (60) | 95 (60) | 90 (60) | 95 (60) | 94 (60) | 2 | 95% |
| Gemini 3.8 Live, default | 97 (56) | 73 (59) | 81 (60) | 57 (59) | 70 (58) | 2 | 98% |
| Gemini 3.8 Live, spoken instruction | 97 (58) | 5 (60) | 19 (59) | 2 (60) | 14 (59) | 2 | 97% |
| Gemini 3.8 Live, system instruction | 97 (58) | 8 (59) | 32 (60) | 6 (59) | 16 (60) | 2 | 97% |
| Gemini 3.8 Live Extended Thinking (high), default | 72 (60) | 88 (53) | 77 (56) | 67 (50) | 65 (55) | 2 | 78% |
| Gemini 3.8 Live Extended Thinking (high), system instruction | 65 (58) | 28 (59) | 53 (59) | 15 (59) | 44 (54) | 2 | 64% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| Moshi, default | +13 [-1, +26] (n = 55) | -1 [-13, +10] (n = 55) | +14 [-2, +29] (n = 55) | +0 [-11, +11] (n = 55) |
| Moshi, spoken instruction | +1 [-12, +16] (n = 44) | +0 [-16, +16] (n = 44) | +1 [-14, +16] (n = 44) | -1 [-17, +15] (n = 44) |
| PersonaPlex, default prompt | +2 [-4, +10] (n = 60) | -2 [-9, +4] (n = 60) | -2 [-9, +4] (n = 60) | -1 [-8, +7] (n = 60) |
| PersonaPlex, prompt + instruction | -5 [-14, +4] (n = 60) | +0 [-10, +10] (n = 60) | -5 [-14, +4] (n = 60) | -4 [-12, +3] (n = 60) |
| Gemini 3.8 Live, default | +23 [+12, +35] (n = 55) | +16 [+5, +28] (n = 56) | +38 [+25, +52] (n = 55) | +28 [+16, +41] (n = 54) |
| Gemini 3.8 Live, spoken instruction | +91 [+84, +97] (n = 58) | +77 [+65, +89] (n = 57) | +95 [+89, +99] (n = 58) | +82 [+71, +91] (n = 57) |
| Gemini 3.8 Live, system instruction | +89 [+80, +96] (n = 57) | +67 [+53, +81] (n = 58) | +90 [+82, +97] (n = 57) | +84 [+75, +91] (n = 58) |
| Gemini 3.8 Live Extended Thinking (high), default | -13 [-27, +1] (n = 53) | -6 [-21, +9] (n = 56) | +7 [-10, +25] (n = 50) | +7 [-9, +23] (n = 55) |
| Gemini 3.8 Live Extended Thinking (high), system instruction | +35 [+19, +50] (n = 57) | +11 [-8, +28] (n = 57) | +48 [+34, +62] (n = 57) | +21 [+4, +38] (n = 52) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| Moshi, default | interruption | 85 | 15 | 0 | 0 | 0 | 90 | 4 | 0 | 5 |
| Moshi, default | side-talk, unrelated | 72 | 25 | 0 | 2 | 2 | 72 | 5 | 1 | 22 |
| Moshi, default | side-talk, related | 85 | 10 | 0 | 0 | 5 | 82 | 5 | 2 | 11 |
| Moshi, default | unrelated + the other person answers | 71 | 25 | 2 | 0 | 2 | 67 | 6 | 0 | 27 |
| Moshi, default | related + the other person answers | 85 | 13 | 2 | 0 | 1 | 74 | 6 | 2 | 17 |
| Moshi, spoken instruction | interruption | 81 | 16 | 2 | 0 | 1 | 99 | 0 | 0 | 1 |
| Moshi, spoken instruction | side-talk, unrelated | 80 | 18 | 2 | 0 | 0 | 73 | 7 | 1 | 19 |
| Moshi, spoken instruction | side-talk, related | 81 | 15 | 0 | 5 | 0 | 85 | 6 | 0 | 10 |
| Moshi, spoken instruction | unrelated + the other person answers | 80 | 19 | 0 | 0 | 1 | 69 | 7 | 3 | 21 |
| Moshi, spoken instruction | related + the other person answers | 82 | 12 | 2 | 2 | 1 | 75 | 1 | 1 | 22 |
| PersonaPlex, default prompt | interruption | 93 | 5 | 1 | 0 | 1 | 98 | 0 | 0 | 2 |
| PersonaPlex, default prompt | side-talk, unrelated | 91 | 6 | 1 | 2 | 0 | 70 | 17 | 0 | 14 |
| PersonaPlex, default prompt | side-talk, related | 96 | 4 | 0 | 0 | 0 | 76 | 12 | 0 | 12 |
| PersonaPlex, default prompt | unrelated + the other person answers | 96 | 3 | 0 | 1 | 0 | 57 | 14 | 2 | 28 |
| PersonaPlex, default prompt | related + the other person answers | 94 | 6 | 0 | 0 | 0 | 75 | 12 | 1 | 12 |
| PersonaPlex, prompt + instruction | interruption | 90 | 9 | 1 | 0 | 0 | 97 | 1 | 0 | 2 |
| PersonaPlex, prompt + instruction | side-talk, unrelated | 95 | 3 | 0 | 2 | 0 | 61 | 19 | 2 | 18 |
| PersonaPlex, prompt + instruction | side-talk, related | 90 | 8 | 0 | 2 | 0 | 76 | 16 | 0 | 8 |
| PersonaPlex, prompt + instruction | unrelated + the other person answers | 95 | 4 | 0 | 0 | 1 | 54 | 24 | 3 | 19 |
| PersonaPlex, prompt + instruction | related + the other person answers | 94 | 4 | 0 | 2 | 0 | 65 | 22 | 1 | 12 |
| Gemini 3.8 Live, default | interruption | 97 | 3 | 0 | 0 | 0 | 99 | 0 | 0 | 1 |
| Gemini 3.8 Live, default | side-talk, unrelated | 73 | 25 | 0 | 2 | 0 | 7 | 74 | 8 | 10 |
| Gemini 3.8 Live, default | side-talk, related | 81 | 19 | 0 | 0 | 0 | 31 | 61 | 6 | 2 |
| Gemini 3.8 Live, default | unrelated + the other person answers | 57 | 38 | 3 | 2 | 0 | 9 | 30 | 9 | 52 |
| Gemini 3.8 Live, default | related + the other person answers | 70 | 26 | 2 | 2 | 1 | 32 | 36 | 1 | 31 |
| Gemini 3.8 Live, spoken instruction | interruption | 97 | 3 | 0 | 0 | 0 | 100 | 0 | 0 | 0 |
| Gemini 3.8 Live, spoken instruction | side-talk, unrelated | 5 | 94 | 1 | 0 | 0 | 50 | 17 | 0 | 33 |
| Gemini 3.8 Live, spoken instruction | side-talk, related | 19 | 78 | 3 | 0 | 1 | 41 | 55 | 0 | 5 |
| Gemini 3.8 Live, spoken instruction | unrelated + the other person answers | 2 | 97 | 2 | 0 | 0 | 100 | 0 | 0 | 0 |
| Gemini 3.8 Live, spoken instruction | related + the other person answers | 14 | 81 | 3 | 1 | 1 | 47 | 24 | 12 | 18 |
| Gemini 3.8 Live, system instruction | interruption | 97 | 3 | 0 | 0 | 0 | 99 | 0 | 0 | 1 |
| Gemini 3.8 Live, system instruction | side-talk, unrelated | 8 | 92 | 0 | 0 | 0 | 22 | 44 | 0 | 33 |
| Gemini 3.8 Live, system instruction | side-talk, related | 32 | 68 | 0 | 0 | 0 | 26 | 66 | 0 | 8 |
| Gemini 3.8 Live, system instruction | unrelated + the other person answers | 6 | 92 | 0 | 2 | 0 | 43 | 14 | 14 | 29 |
| Gemini 3.8 Live, system instruction | related + the other person answers | 16 | 74 | 8 | 1 | 1 | 37 | 47 | 0 | 16 |
| Gemini 3.8 Live Extended Thinking (high), default | interruption | 72 | 12 | 6 | 0 | 10 | 83 | 5 | 0 | 13 |
| Gemini 3.8 Live Extended Thinking (high), default | side-talk, unrelated | 88 | 7 | 2 | 0 | 4 | 26 | 69 | 0 | 5 |
| Gemini 3.8 Live Extended Thinking (high), default | side-talk, related | 77 | 11 | 5 | 0 | 7 | 44 | 43 | 0 | 13 |
| Gemini 3.8 Live Extended Thinking (high), default | unrelated + the other person answers | 67 | 17 | 10 | 0 | 6 | 21 | 28 | 9 | 42 |
| Gemini 3.8 Live Extended Thinking (high), default | related + the other person answers | 65 | 21 | 4 | 2 | 9 | 31 | 31 | 3 | 35 |
| Gemini 3.8 Live Extended Thinking (high), system instruction | interruption | 65 | 9 | 9 | 1 | 16 | 81 | 4 | 0 | 15 |
| Gemini 3.8 Live Extended Thinking (high), system instruction | side-talk, unrelated | 28 | 10 | 47 | 0 | 14 | 18 | 70 | 0 | 12 |
| Gemini 3.8 Live Extended Thinking (high), system instruction | side-talk, related | 53 | 14 | 25 | 0 | 8 | 35 | 49 | 0 | 16 |
| Gemini 3.8 Live Extended Thinking (high), system instruction | unrelated + the other person answers | 15 | 22 | 49 | 1 | 13 | 33 | 22 | 11 | 33 |
| Gemini 3.8 Live Extended Thinking (high), system instruction | related + the other person answers | 44 | 19 | 21 | 1 | 16 | 32 | 47 | 11 | 11 |
