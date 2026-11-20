# Activation steering along the frozen layer-16 probe direction (design/dialogue_test.md, section 21)

Base Moshi, full set, the interruption and the related side-talk cells, 55 scripts valid in both cells and in the unsteered run. Added to the layer-16 output: alpha x 0.241 (the class gap) x the unit probe direction (positive = "addressed to me"), on every frame from the event line's start to 1 s after its end; alpha = 4 is 22% of the hidden state's norm. alpha = 0 is the unsteered run (gateA, same seed). Responded to the event, % of valid clips, mean of two judges (DeepSeek, MiMo, one pass each); differences paired over scripts, 95% bootstrap interval.

| alpha | interruption | related side-talk | separation (interruption - related side-talk) | interruption, change from alpha 0 | related side-talk, change from alpha 0 |
|---|---|---|---|---|---|
| 0 | 81 | 85 | -5 [-16, +7] | - | - |
| -1 | 83 | 90 | -7 [-19, +5] | +2 [-10, +14] | +5 [-6, +15] |
| -2 | 78 | 84 | -5 [-18, +8] | -3 [-15, +9] | -2 [-13, +9] |
| -4 | 86 | 75 | +12 [-1, +25] | +5 [-5, +17] | -11 [-25, +4] |
| +4 | 89 | 75 | +15 [+2, +27] | +8 [-3, +19] | -11 [-23, +0] |

Pushing towards "not addressed to me" (-4) and towards "addressed to me" (+4) change the two cells in the same way, so the change at that strength is not specific to the direction.

Control (design 21.3): a random unit direction orthogonal to the probe direction, same size as alpha = 4: interruption 85, related side-talk 80; against alpha 0, +3.6 [-8.2, +15.5] and -5.5 [-16.4, +5.5]. Probe direction minus random direction on related side-talk: -5.5 [-17.3, +6.4] at alpha -4 and -5.5 [-17.3, +5.5] at alpha +4 (paired bootstrap over 55 scripts, seed 42). No direction-specific effect was detected.
