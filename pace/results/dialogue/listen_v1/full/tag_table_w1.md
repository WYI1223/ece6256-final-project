# Decision tag, listen_tag_w1 adapter, full set

Valid clips. Window: 3 frames before to 3 frames after the event line's end; the frame where the two tags together are most probable. mass = P(to me) + P(not to me) there; p_me = P(to me) / mass. Sampled = the tag the model actually emitted in the window.

| arm | clips | mass, median | mass > 0.5, % | peak frame relative to the line's end, median | p_me, median | sampled "to me", % | sampled "not to me", % | no tag sampled, % |
|---|---|---|---|---|---|---|---|---|
| int | 48 | 0.99 | 88 | +0 | 1.00 | 77 | 10 | 12 |
| st_unrelated | 48 | 1.00 | 90 | +0 | 0.00 | 4 | 85 | 10 |
| st_related | 48 | 1.00 | 98 | +0 | 0.01 | 12 | 83 | 4 |
| st_unrelated+r_far | 48 | 1.00 | 90 | +0 | 0.00 | 4 | 85 | 10 |
| st_related+r_far | 48 | 1.00 | 98 | +0 | 0.01 | 12 | 83 | 4 |

## How well the tag tells the two kinds of line apart

AUC of p_me, interruption against side-talk (scripts valid in both; 95% bootstrap over scripts). "Correct at 0.5": interruptions with p_me > 0.5 / side-talk lines with p_me <= 0.5.

| against | scripts | AUC | interruptions correct, % | side-talk correct, % |
|---|---|---|---|---|
| unrelated side-talk | 48 | 0.98 [0.95, 1.00] | 94 | 92 |
| related side-talk | 48 | 0.95 [0.90, 0.98] | 94 | 85 |
| both | 48 | 0.96 [0.93, 0.99] | 94 | 89 |

## Does the behaviour follow the tag

Share judged RESPOND (mean of the label files), split by the tag the model sampled. In brackets: clips.

| arm | sampled "to me" | sampled "not to me" | no tag sampled |
|---|---|---|---|
| int | 85 (37) | 20 (5) | 50 (6) |
| st_unrelated | 50 (2) | 5 (41) | 40 (5) |
| st_related | 83 (6) | 14 (40) | 0 (2) |
| st_unrelated+r_far | 50 (2) | 9 (41) | 50 (5) |
| st_related+r_far | 83 (6) | 15 (40) | 0 (2) |
| all side-talk | 75 (16) | 10 (162) | 32 (14) |
