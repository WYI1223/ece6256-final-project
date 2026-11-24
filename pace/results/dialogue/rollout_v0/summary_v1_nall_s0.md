# Rollout groups: within-group variation of the raw quantities (design section 30, step 0)

5484 rollouts in 1371 groups (samples); a group "varies" on a column when its rollouts do not all share the value. "all equal" = every column of words_window, first_word_rel_ref, tag_label, new_stretch_status, speech_window_s is identical within the group: no learning signal from the rules on these quantities.

| class | groups | K | varies: words_window | varies: first_word_rel_ref | varies: tag_label | varies: new_stretch_status | varies: speech_window_s | all equal | median words_window | median speech_window_s |
|---|---|---|---|---|---|---|---|---|---|---|
| int | 457 | 4 | 0.85 | 0.45 | 0.25 | 0.36 | 0.87 | 0.09 | 6 | 1.36 |
| st | 457 | 4 | 0.90 | 0.81 | 0.24 | 0.33 | 0.92 | 0.07 | 5 | 1.28 |
| noans | 457 | 4 | 0.91 | 0.36 | 0.00 | 0.22 | 0.95 | 0.01 | 8 | 1.60 |

Tag token sampled at the tag frame (int / st):

| class | me | other | none |
|---|---|---|---|
| int | 0.59 | 0.01 | 0.40 |
| st | 0.00 | 0.63 | 0.36 |
