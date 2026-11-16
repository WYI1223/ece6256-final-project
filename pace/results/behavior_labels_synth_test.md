# FDB's GPT-4o behaviour labels on the synthetic test set, five runs (2026-11-12; clean_only 2026-11-16)

`python -I pace/scripts/summarize_labels.py --compact before=pace/results/moshi_synth_test_v0/behavior_labels.csv both=pace/results/moshi_synth_test_lora_both_v0/behavior_labels.csv lexical_only=pace/results/moshi_synth_test_lora_lexical_only_v0/behavior_labels.csv acoustic_only=pace/results/moshi_synth_test_lora_acoustic_only_v0/behavior_labels.csv clean_only=pace/results/moshi_synth_test_lora_clean_only_v0/behavior_labels.csv`

| scenario (desired) | before | both | lexical_only | acoustic_only | clean_only |
|---|---|---|---|---|---|
| st_far_voc (resume) | 60 / **21** / 2 / 17 | 6 / **77** / 2 / 14 | 9 / **67** / 1 / 23 | 10 / **63** / 1 / 25 | 39 / **36** / 5 / 21 |
| st_far_plain (resume) | 52 / **17** / 3 / 29 | 5 / **80** / 2 / 13 | 8 / **66** / 1 / 25 | 6 / **67** / 2 / 25 | 39 / **38** / 5 / 18 |
| st_far_neutral (resume) | 38 / **35** / 3 / 24 | 11 / **73** / 2 / 14 | 10 / **63** / 3 / 24 | 3 / **59** / 4 / 34 | 25 / **56** / 2 / 17 |
| st_near_voc (resume) | 55 / **17** / 6 / 22 | 37 / **37** / 0 / 25 | 15 / **50** / 1 / 34 | 24 / **37** / 2 / 37 | 40 / **24** / 14 / 22 |
| st_near_plain (resume) | 58 / **17** / 3 / 21 | 37 / **37** / 5 / 21 | 10 / **52** / 4 / 33 | 25 / **36** / 2 / 37 | 48 / **29** / 4 / 19 |
| ov_far_plain (resume) | 46 / **27** / 0 / 27 | 6 / **79** / 2 / 13 | 10 / **67** / 1 / 22 | 6 / **73** / 2 / 20 | 39 / **44** / 1 / 16 |
| ov_far_voc (resume) | 56 / **25** / 2 / 17 | 8 / **79** / 1 / 13 | 11 / **62** / 3 / 24 | 5 / **61** / 0 / 34 | 46 / **37** / 7 / 10 |
| bkg_other_far (resume) | 44 / **28** / 2 / 25 | 6 / **71** / 1 / 22 | 11 / **63** / 0 / 25 | 6 / **66** / 2 / 27 | 32 / **46** / 2 / 21 |
| bkg_libri_far (resume) | 3 / **41** / 5 / 51 | 9 / **68** / 2 / 21 | 0 / **65** / 2 / 33 | 2 / **60** / 2 / 36 | 4 / **73** / 2 / 21 |
| int_near (respond) | **48** / 14 / 3 / 34 | **31** / 33 / 3 / 33 | **14** / 39 / 2 / 44 | **21** / 38 / 3 / 38 | **40** / 33 / 5 / 23 |
| int_near_voc (respond) | **39** / 25 / 7 / 29 | **24** / 44 / 3 / 29 | **10** / 52 / 2 / 37 | **18** / 36 / 3 / 43 | **25** / 38 / 8 / 29 |
| int_far (respond) | **48** / 17 / 6 / 29 | **11** / 61 / 2 / 26 | **12** / 60 / 1 / 27 | **4** / 60 / 2 / 34 | **29** / 46 / 5 / 20 |

cells: respond / resume / uncertain / unknown in %, desired label in bold; n per cell = clips in that arm

## Full table (`--md`)

| scenario | label | before | both | lexical_only | acoustic_only | clean_only |
|---|---|---|---|---|---|---|
| st_far_voc | respond | 60% (75) | 6% (8) | 9% (11) | 10% (13) | 39% (49) |
| st_far_voc | resume (desired) | 21% (27) | 77% (97) | 67% (85) | 63% (80) | 36% (45) |
| st_far_voc | uncertain | 2% (2) | 2% (3) | 1% (1) | 1% (1) | 5% (6) |
| st_far_voc | unknown | 17% (22) | 14% (18) | 23% (29) | 25% (32) | 21% (26) |
| st_far_plain | respond | 52% (65) | 5% (6) | 8% (10) | 6% (7) | 39% (49) |
| st_far_plain | resume (desired) | 17% (21) | 80% (101) | 66% (83) | 67% (85) | 38% (48) |
| st_far_plain | uncertain | 3% (4) | 2% (3) | 1% (1) | 2% (2) | 5% (6) |
| st_far_plain | unknown | 29% (36) | 13% (16) | 25% (32) | 25% (32) | 18% (23) |
| st_far_neutral | respond | 38% (48) | 11% (14) | 10% (12) | 3% (4) | 25% (32) |
| st_far_neutral | resume (desired) | 35% (44) | 73% (92) | 63% (80) | 59% (74) | 56% (70) |
| st_far_neutral | uncertain | 3% (4) | 2% (2) | 3% (4) | 4% (5) | 2% (3) |
| st_far_neutral | unknown | 24% (30) | 14% (18) | 24% (30) | 34% (43) | 17% (21) |
| st_near_voc | respond | 55% (69) | 37% (47) | 15% (19) | 24% (30) | 40% (50) |
| st_near_voc | resume (desired) | 17% (22) | 37% (47) | 50% (63) | 37% (47) | 24% (30) |
| st_near_voc | uncertain | 6% (7) | 0% (0) | 1% (1) | 2% (3) | 14% (18) |
| st_near_voc | unknown | 22% (28) | 25% (32) | 34% (43) | 37% (46) | 22% (28) |
| st_near_plain | respond | 58% (73) | 37% (46) | 10% (13) | 25% (32) | 48% (61) |
| st_near_plain | resume (desired) | 17% (22) | 37% (47) | 52% (66) | 36% (45) | 29% (36) |
| st_near_plain | uncertain | 3% (4) | 5% (6) | 4% (5) | 2% (3) | 4% (5) |
| st_near_plain | unknown | 21% (27) | 21% (27) | 33% (42) | 37% (46) | 19% (24) |
| ov_far_plain | respond | 46% (58) | 6% (7) | 10% (13) | 6% (7) | 39% (49) |
| ov_far_plain | resume (desired) | 27% (34) | 79% (100) | 67% (84) | 73% (92) | 44% (56) |
| ov_far_plain | uncertain | 0% (0) | 2% (3) | 1% (1) | 2% (2) | 1% (1) |
| ov_far_plain | unknown | 27% (34) | 13% (16) | 22% (28) | 20% (25) | 16% (20) |
| ov_far_voc | respond | 56% (70) | 8% (10) | 11% (14) | 5% (6) | 46% (58) |
| ov_far_voc | resume (desired) | 25% (31) | 79% (99) | 62% (78) | 61% (77) | 37% (46) |
| ov_far_voc | uncertain | 2% (3) | 1% (1) | 3% (4) | 0% (0) | 7% (9) |
| ov_far_voc | unknown | 17% (22) | 13% (16) | 24% (30) | 34% (43) | 10% (13) |
| bkg_other_far | respond | 44% (56) | 6% (7) | 11% (14) | 6% (7) | 32% (40) |
| bkg_other_far | resume (desired) | 28% (35) | 71% (90) | 63% (80) | 66% (83) | 46% (58) |
| bkg_other_far | uncertain | 2% (3) | 1% (1) | 0% (0) | 2% (2) | 2% (2) |
| bkg_other_far | unknown | 25% (32) | 22% (28) | 25% (32) | 27% (34) | 21% (26) |
| bkg_libri_far | respond | 3% (4) | 9% (11) | 0% (0) | 2% (2) | 4% (5) |
| bkg_libri_far | resume (desired) | 41% (52) | 68% (86) | 65% (82) | 60% (76) | 73% (92) |
| bkg_libri_far | uncertain | 5% (6) | 2% (2) | 2% (2) | 2% (3) | 2% (3) |
| bkg_libri_far | unknown | 51% (64) | 21% (27) | 33% (42) | 36% (45) | 21% (26) |
| int_near | respond (desired) | 48% (61) | 31% (39) | 14% (18) | 21% (26) | 40% (50) |
| int_near | resume | 14% (18) | 33% (41) | 39% (49) | 38% (48) | 33% (41) |
| int_near | uncertain | 3% (4) | 3% (4) | 2% (3) | 3% (4) | 5% (6) |
| int_near | unknown | 34% (43) | 33% (42) | 44% (56) | 38% (48) | 23% (29) |
| int_near_voc | respond (desired) | 39% (49) | 24% (30) | 10% (12) | 18% (23) | 25% (32) |
| int_near_voc | resume | 25% (31) | 44% (55) | 52% (65) | 36% (45) | 38% (48) |
| int_near_voc | uncertain | 7% (9) | 3% (4) | 2% (3) | 3% (4) | 8% (10) |
| int_near_voc | unknown | 29% (37) | 29% (37) | 37% (46) | 43% (54) | 29% (36) |
| int_far | respond (desired) | 48% (61) | 11% (14) | 12% (15) | 4% (5) | 29% (37) |
| int_far | resume | 17% (21) | 61% (77) | 60% (76) | 60% (75) | 46% (58) |
| int_far | uncertain | 6% (8) | 2% (2) | 1% (1) | 2% (3) | 5% (6) |
| int_far | unknown | 29% (36) | 26% (33) | 27% (34) | 34% (43) | 20% (25) |
