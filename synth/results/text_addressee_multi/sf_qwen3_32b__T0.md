# sf_qwen3_32b (Qwen/Qwen3-32B), condition T0: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_far_plain | not addressed | 126 | 5% | 25% | 70% | 84% |
| st_far_neutral | not addressed | 126 | 0% | 94% | 6% | 100% |
| st_near_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_plain | not addressed | 126 | 2% | 25% | 73% | 91% |
| ov_far_plain | not addressed | 126 | 3% | 26% | 71% | 89% |
| ov_far_voc | not addressed | 126 | 0% | 99% | 1% | 100% |
| bkg_other_far | not addressed | 126 | 2% | 26% | 71% | 92% |
| int_near | addressed | 126 | 58% | 0% | 42% | 100% |
| int_near_voc | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 55% | 0% | 45% | 100% |
| all | | 1386 | | | 34% | 98% |
