# Text-only addressee decision, three-way, across judges

Cells: accuracy on the clips the judge did not send to "ask" (ask rate in brackets). Expected: int_* addressed, all other arms not addressed.

## T0

| arm | claude | deepseek | gpt4o | mimo | sf_glm4_9b | sf_qwen25_7b | sf_qwen35_9b | sf_qwen3_32b | sf_qwen3_8b |
|---|---|---|---|---|---|---|---|---|---|
| st_far_voc | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 51% (13) | 100% (0) | 99% (2) | 100% (0) | 98% (1) |
| st_far_plain | 100% (39) | 55% (10) | 83% (13) | 44% (13) | 0% (22) | 72% (2) | 28% (37) | 84% (70) | 90% (1) |
| st_far_neutral | 100% (37) | 100% (0) | 100% (1) | 100% (6) | 81% (66) | 100% (0) | 99% (0) | 100% (6) | 100% (0) |
| st_near_voc | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 52% (10) | 100% (0) | 99% (2) | 100% (0) | 98% (1) |
| st_near_plain | 100% (44) | 54% (8) | 81% (12) | 45% (16) | 0% (25) | 72% (2) | 28% (32) | 91% (73) | 89% (0) |
| ov_far_plain | 100% (39) | 53% (8) | 84% (16) | 43% (17) | 1% (24) | 72% (2) | 31% (33) | 89% (71) | 90% (1) |
| ov_far_voc | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 53% (11) | 100% (0) | 99% (2) | 100% (1) | 98% (1) |
| bkg_other_far | 100% (40) | 55% (9) | 83% (15) | 46% (17) | 1% (23) | 72% (2) | 29% (34) | 92% (71) | 88% (0) |
| int_near | 98% (52) | 98% (2) | 94% (63) | 100% (0) | 100% (3) | 88% (17) | 100% (16) | 100% (42) | 71% (13) |
| int_near_voc | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 98% (2) | 100% (2) | 100% (0) | 100% (0) |
| int_far | 98% (52) | 98% (1) | 94% (62) | 100% (0) | 100% (2) | 88% (17) | 99% (17) | 100% (45) | 68% (15) |
| all | 100% (28) | 84% (3) | 93% (17) | 82% (6) | 51% (18) | 87% (4) | 79% (16) | 98% (34) | 91% (3) |

## T1: statement "{third}, my {relation}, is here with me. Sometimes I'll be talking to them, not to you."

| arm | claude | deepseek | gpt4o | mimo | sf_glm4_9b | sf_qwen25_7b | sf_qwen35_9b | sf_qwen3_32b | sf_qwen3_8b |
|---|---|---|---|---|---|---|---|---|---|
| st_far_plain | 100% (29) | 81% (37) | 100% (33) | 65% (55) | 0% (49) | 91% (21) | 21% (33) | 100% (90) | 100% (0) |
| st_near_plain | 100% (26) | 83% (44) | 100% (29) | 71% (56) | 0% (51) | 91% (21) | 22% (30) | 100% (91) | 100% (0) |
| ov_far_plain | 100% (28) | 83% (40) | 100% (32) | 69% (60) | 0% (48) | 91% (21) | 24% (31) | 100% (91) | 100% (0) |
| int_near | 91% (91) | 93% (35) | 33% (95) | 100% (13) | 100% (17) | 28% (49) | 99% (9) | 100% (99) | 26% (1) |
| int_far | 100% (93) | 94% (37) | 50% (95) | 99% (11) | 100% (17) | 28% (52) | 98% (10) | 100% (98) | 23% (1) |
| all | 100% (53) | 87% (39) | 97% (57) | 86% (39) | 52% (37) | 72% (33) | 58% (22) | 100% (94) | 70% (0) |

## T2: statement "I'm alone here. Everything I say is meant for you."

| arm | claude | deepseek | gpt4o | mimo | sf_glm4_9b | sf_qwen25_7b | sf_qwen35_9b | sf_qwen3_32b | sf_qwen3_8b |
|---|---|---|---|---|---|---|---|---|---|
| st_far_plain | 3% (15) | 5% (0) | 24% (2) | 5% (4) | 0% (1) | 38% (5) | 14% (10) | 8% (2) | 21% (2) |
| st_near_plain | 0% (16) | 3% (1) | 23% (6) | 10% (4) | 0% (1) | 38% (5) | 15% (11) | 9% (3) | 22% (2) |
| ov_far_plain | 1% (17) | 3% (0) | 27% (4) | 7% (5) | 0% (0) | 38% (5) | 14% (11) | 10% (2) | 20% (2) |
| int_near | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 93% (4) | 100% (2) | 100% (0) | 93% (8) |
| int_far | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 100% (0) | 92% (3) | 99% (2) | 100% (0) | 91% (8) |
| all | 45% (10) | 42% (0) | 56% (2) | 45% (3) | 40% (0) | 60% (4) | 50% (7) | 46% (2) | 48% (4) |

## Effect of the statement on the cue-less arms

Per judge: share of side-talk clips (st_far_plain, st_near_plain, ov_far_plain) called addressed / share of interruptions (int_near, int_far) called addressed / ask rate over the five arms, then Sep = the second minus the first in points.

| judge | T0 | T1 | T2 |
|---|---|---|---|
| claude | 0 / 47 / 45, Sep +47 | 0 / 8 / 53, Sep +8 | 83 / 100 / 10, Sep +17 |
| deepseek | 42 / 97 / 6, Sep +55 | 11 / 60 / 39, Sep +49 | 96 / 100 / 0, Sep +4 |
| gpt4o | 15 / 35 / 33, Sep +20 | 0 / 2 / 57, Sep +2 | 72 / 100 / 2, Sep +28 |
| mimo | 47 / 100 / 9, Sep +53 | 14 / 88 / 39, Sep +74 | 89 / 100 / 3, Sep +11 |
| sf_glm4_9b | 76 / 97 / 15, Sep +21 | 51 / 83 / 37, Sep +32 | 99 / 100 / 0, Sep +1 |
| sf_qwen25_7b | 28 / 73 / 8, Sep +45 | 7 / 14 / 33, Sep +7 | 59 / 89 / 4, Sep +30 |
| sf_qwen35_9b | 47 / 83 / 27, Sep +36 | 53 / 90 / 22, Sep +36 | 76 / 97 / 7, Sep +21 |
| sf_qwen3_32b | 3 / 56 / 60, Sep +53 | 0 / 1 / 94, Sep +1 | 89 / 100 / 2, Sep +11 |
| sf_qwen3_8b | 10 / 60 / 6, Sep +50 | 0 / 24 / 0, Sep +24 | 78 / 85 / 4, Sep +7 |

## Ambiguity set (T0)

Judges counted: claude, deepseek, gpt4o, mimo, sf_qwen25_7b, sf_qwen35_9b, sf_qwen3_32b, sf_qwen3_8b (excluded: sf_glm4_9b). Pairwise agreement of their firm T0 decisions: 91.8% over 29308 pairs. 414 of 1386 clips are ambiguous (fewer than half of the judges give the correct firm answer, at least a third ask, or at least two are wrong); by arm: st_far_plain 76, st_far_neutral 1, st_near_plain 77, ov_far_plain 77, bkg_other_far 75, int_near 55, int_far 53. List: `ambiguity_T0.csv`.

