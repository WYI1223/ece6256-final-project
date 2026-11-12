# sf_qwen3_8b (Qwen/Qwen3-8B), condition T0: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_voc | not addressed | 126 | 2% | 98% | 1% | 98% |
| st_far_plain | not addressed | 126 | 10% | 89% | 1% | 90% |
| st_far_neutral | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_voc | not addressed | 126 | 2% | 98% | 1% | 98% |
| st_near_plain | not addressed | 126 | 11% | 89% | 0% | 89% |
| ov_far_plain | not addressed | 126 | 10% | 90% | 1% | 90% |
| ov_far_voc | not addressed | 126 | 2% | 98% | 1% | 98% |
| bkg_other_far | not addressed | 126 | 12% | 88% | 0% | 88% |
| int_near | addressed | 126 | 62% | 25% | 13% | 71% |
| int_near_voc | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 58% | 27% | 15% | 68% |
| all | | 1386 | | | 3% | 91% |
