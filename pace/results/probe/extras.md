# Probe follow-ups (layer 16, whole-event mean, plain cells)

## Verb hold-out

Train on interruptions whose third word is repeat / explain and side-talk whose third word is check / remember; test on every other verb (and the reverse). AUC on the held-out verbs; the in-distribution GroupKFold AUC of the same cells for reference.

| model | cell | n train / test | AUC held-out verbs | reverse (train other, test repeat-explain / check-remember) | in-distribution (grouped 5-fold) |
|---|---|---|---|---|---|
| moshi | near_plain | 82 / 170 | 0.97 | 1.00 | 1.00 |
| moshi | far_plain | 82 / 170 | 0.93 | 0.99 | 1.00 |
| lora_both | near_plain | 82 / 170 | 0.91 | 0.95 | 0.96 |
| lora_both | far_plain | 82 / 170 | 0.55 | 0.54 | 0.75 |
| lora_lexical_only | near_plain | 82 / 170 | 0.81 | 0.91 | 0.91 |
| lora_lexical_only | far_plain | 82 / 170 | 0.56 | 0.55 | 0.79 |
| lora_acoustic_only | near_plain | 82 / 170 | 0.81 | 0.92 | 0.91 |
| lora_acoustic_only | far_plain | 82 / 170 | 0.50 | 0.55 | 0.75 |

## Probe score vs the judge's label (base Moshi)

Out-of-fold probe score (positive = interruption-like) of each clip, grouped 5-fold on the plain cell; within one arm, AUC of that score for the judge's C_RESPOND vs the other labels, and the mean score by label.

| arm | n | respond % | AUC(score -> respond) | mean score respond / resume / other |
|---|---|---|---|---|
| st_near_plain | 126 | 58% | 0.60 | -5.53 / -6.84 / -6.18 |
| int_near | 126 | 48% | 0.54 | +6.11 / +5.37 / +5.76 |
| st_far_plain | 126 | 52% | 0.41 | -5.70 / -4.69 / -5.03 |
| int_far | 126 | 48% | 0.36 | +5.03 / +6.04 / +6.93 |

## Bag-of-words baseline under the same verb hold-out (plain cells; near and far share the texts)

| split | features | n train / test | AUC |
|---|---|---|---|
| train repeat/explain + check/remember -> test other verbs | whole line | 82 / 170 | 0.90 |
| train repeat/explain + check/remember -> test other verbs | line without the third word | 82 / 170 | 0.89 |
| reverse | whole line | 170 / 82 | 1.00 |
| reverse | line without the third word | 170 / 82 | 1.00 |
