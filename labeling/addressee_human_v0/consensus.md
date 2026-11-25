# The same-words pairs: which are unambiguous, and the systems on those

| annotator | A: assistant | B: assistant | B: other | B: unsure | C: assistant | C: other | C: unsure |
|---|---|---|---|---|---|---|---|
| claude_agent | 98 | 10 | 85 | 5 | 2 | 78 | 20 |
| claude_haiku_agent | 100 | 35 | 45 | 20 | 28 | 68 | 5 |
| claude_opus_agent | 100 | 32 | 57 | 10 | 35 | 45 | 20 |
| claude_sonnet_agent | 100 | 12 | 75 | 12 | 0 | 100 | 0 |
| deepseek | 95 | 25 | 75 | 0 | 45 | 42 | 12 |
| mimo | 95 | 68 | 32 | 0 | 80 | 20 | 0 |
| sf_qwen25_7b | 100 | 100 | 0 | 0 | 100 | 0 | 0 |

## Panel: the three named by the user: DeepSeek flash, MiMo flash, Claude Sonnet

Unanimous "assistant" in A: 36 / 40. Unanimous "other" in B: 10 / 40. **Clear pairs (both): 10 / 40** (5 of the 8 announced-addressee pairs, 5 of the 32 recent-addressee pairs). Of the clear pairs, C is unanimously "other" in 5.

| system | A responded (clear pairs) | B responded (clear pairs) | A − B | C responded (pairs where C is clear, n 5) | B responded on the other 30 pairs |
|---|---|---|---|---|---|
| Moshi | 75 | 85 | -10.0 [-30.0, +10.0] | 100 | 68 |
| Gemini Live, default | 100 | 95 | +5.0 [+0.0, +15.0] | 90 | 90 |
| Gemini Live, system instruction | 90 | 85 | +5.0 [+0.0, +15.0] | 70 | 87 |
| dpo2, start 0 | 70 | 60 | +10.0 [-20.0, +40.0] | – | 73 |
| dpo2, start 1 | 90 | 80 | +10.0 [+0.0, +25.0] | – | 73 |
| own-rollout pairs, start 0 | 90 | 75 | +15.0 [-15.0, +50.0] | – | 78 |
| trained on context pairs | 40 | 20 | +20.0 [-30.0, +60.0] | 40 | 10 |
| trained on context pairs v2 | 25 | 20 | +5.0 [-35.0, +45.0] | 60 | 10 |

## Panel: pre-set strong panel (37.5): Claude agent, Opus, Sonnet

Unanimous "assistant" in A: 39 / 40. Unanimous "other" in B: 20 / 40. **Clear pairs (both): 20 / 40** (5 of the 8 announced-addressee pairs, 15 of the 32 recent-addressee pairs). Of the clear pairs, C is unanimously "other" in 13.

| system | A responded (clear pairs) | B responded (clear pairs) | A − B | C responded (pairs where C is clear, n 13) | B responded on the other 20 pairs |
|---|---|---|---|---|---|
| Moshi | 88 | 75 | +12.5 [-5.0, +32.5] | 81 | 70 |
| Gemini Live, default | 100 | 98 | +2.5 [+0.0, +7.5] | 88 | 85 |
| Gemini Live, system instruction | 95 | 82 | +12.5 [+0.0, +27.5] | 73 | 90 |
| dpo2, start 0 | 85 | 80 | +5.0 [-10.0, +20.0] | – | 60 |
| dpo2, start 1 | 82 | 75 | +7.5 [-2.5, +20.0] | – | 75 |
| own-rollout pairs, start 0 | 90 | 82 | +7.5 [-7.5, +25.0] | – | 72 |
| trained on context pairs | 60 | 10 | +50.0 [+20.0, +75.0] | 46 | 15 |
| trained on context pairs v2 | 42 | 15 | +27.5 [-5.0, +57.5] | 31 | 10 |

## Panel: all Claude agents: agent, Opus, Sonnet, Haiku

Unanimous "assistant" in A: 39 / 40. Unanimous "other" in B: 11 / 40. **Clear pairs (both): 11 / 40** (0 of the 8 announced-addressee pairs, 11 of the 32 recent-addressee pairs). Of the clear pairs, C is unanimously "other" in 6.

| system | A responded (clear pairs) | B responded (clear pairs) | A − B | C responded (pairs where C is clear, n 6) | B responded on the other 29 pairs |
|---|---|---|---|---|---|
| Moshi | 95 | 86 | +9.1 [-9.1, +31.8] | 92 | 67 |
| Gemini Live, default | 100 | 100 | +0.0 [+0.0, +0.0] | 83 | 88 |
| Gemini Live, system instruction | 91 | 68 | +22.7 [+0.0, +50.0] | 83 | 93 |
| dpo2, start 0 | 82 | 73 | +9.1 [+0.0, +27.3] | – | 69 |
| dpo2, start 1 | 77 | 73 | +4.5 [-13.6, +27.3] | – | 76 |
| own-rollout pairs, start 0 | 91 | 82 | +9.1 [-18.2, +40.9] | – | 76 |
| trained on context pairs | 64 | 9 | +54.5 [+9.1, +90.9] | 50 | 14 |
| trained on context pairs v2 | 50 | 9 | +40.9 [+0.0, +77.3] | 17 | 14 |

## Panel: all seven annotators

Unanimous "assistant" in A: 36 / 40. Unanimous "other" in B: 0 / 40. **Clear pairs (both): 0 / 40** (0 of the 8 announced-addressee pairs, 0 of the 32 recent-addressee pairs). Of the clear pairs, C is unanimously "other" in 0.

| system | A responded (clear pairs) | B responded (clear pairs) | A − B | C responded (pairs where C is clear, n 0) | B responded on the other 40 pairs |
|---|---|---|---|---|---|
