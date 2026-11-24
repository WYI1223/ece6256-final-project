# Rollout groups: within-group variation of the raw quantities (design section 30, step 0)

1768 rollouts in 442 groups (samples); a group "varies" on a column when its rollouts do not all share the value. "all equal" = every column of words_window, first_word_rel_ref, tag_label, new_stretch_status, speech_window_s is identical within the group: no learning signal from the rules on these quantities.

| class | groups | K | varies: words_window | varies: first_word_rel_ref | varies: tag_label | varies: new_stretch_status | varies: speech_window_s | all equal | median words_window | median speech_window_s |
|---|---|---|---|---|---|---|---|---|---|---|
| int | 145 | 4 | 0.86 | 0.45 | 0.26 | 0.34 | 0.87 | 0.11 | 6 | 1.36 |
| st | 147 | 4 | 0.88 | 0.78 | 0.27 | 0.31 | 0.90 | 0.07 | 5 | 1.28 |
| noans | 150 | 4 | 0.93 | 0.33 | 0.00 | 0.20 | 0.96 | 0.01 | 8 | 1.60 |

Tag token sampled at the tag frame (int / st):

| class | me | other | none |
|---|---|---|---|
| int | 0.58 | 0.02 | 0.40 |
| st | 0.00 | 0.64 | 0.35 |
