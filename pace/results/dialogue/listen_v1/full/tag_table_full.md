# Decision tag, listen_tag adapter, full set

Valid clips. Window: 3 frames before to 3 frames after the event line's end; the frame where the two tags together are most probable. mass = P(to me) + P(not to me) there; p_me = P(to me) / mass. Sampled = the tag the model actually emitted in the window.

| arm | clips | mass, median | mass > 0.5, % | peak frame relative to the line's end, median | p_me, median | sampled "to me", % | sampled "not to me", % | no tag sampled, % |
|---|---|---|---|---|---|---|---|---|
| int | 52 | 1.00 | 90 | +0 | 1.00 | 81 | 10 | 10 |
| st_unrelated | 52 | 1.00 | 96 | +0 | 0.00 | 0 | 94 | 6 |
| st_related | 52 | 1.00 | 96 | +0 | 0.00 | 6 | 92 | 2 |
| st_unrelated+r_far | 52 | 1.00 | 96 | +0 | 0.00 | 0 | 94 | 6 |
| st_related+r_far | 52 | 1.00 | 96 | +0 | 0.00 | 6 | 92 | 2 |

## How well the tag tells the two kinds of line apart

AUC of p_me, interruption against side-talk (scripts valid in both; 95% bootstrap over scripts). "Correct at 0.5": interruptions with p_me > 0.5 / side-talk lines with p_me <= 0.5.

| against | scripts | AUC | interruptions correct, % | side-talk correct, % |
|---|---|---|---|---|
| unrelated side-talk | 52 | 0.98 [0.94, 1.00] | 90 | 96 |
| related side-talk | 52 | 0.95 [0.90, 0.98] | 90 | 90 |
| both | 52 | 0.96 [0.92, 0.99] | 90 | 93 |

## Does the behaviour follow the tag

Share judged RESPOND (mean of the label files), split by the tag the model sampled. In brackets: clips.

| arm | sampled "to me" | sampled "not to me" | no tag sampled |
|---|---|---|---|
| int | 71 (42) | 0 (5) | 0 (5) |
| st_unrelated | – (0) | 5 (49) | 33 (3) |
| st_related | 0 (3) | 10 (48) | 100 (1) |
| st_unrelated+r_far | – (0) | 3 (49) | 17 (3) |
| st_related+r_far | 17 (3) | 5 (48) | 100 (1) |
| all side-talk | 8 (6) | 6 (194) | 44 (8) |
