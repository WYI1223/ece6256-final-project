# sf_qwen35_9b (Qwen/Qwen3.5-9B), condition T0: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_voc | not addressed | 126 | 1% | 97% | 2% | 99% |
| st_far_plain | not addressed | 126 | 46% | 17% | 37% | 28% |
| st_far_neutral | not addressed | 126 | 1% | 99% | 0% | 99% |
| st_near_voc | not addressed | 126 | 1% | 98% | 2% | 99% |
| st_near_plain | not addressed | 126 | 49% | 19% | 32% | 28% |
| ov_far_plain | not addressed | 126 | 47% | 21% | 33% | 31% |
| ov_far_voc | not addressed | 126 | 1% | 98% | 2% | 99% |
| bkg_other_far | not addressed | 126 | 47% | 19% | 34% | 29% |
| int_near | addressed | 126 | 84% | 0% | 16% | 100% |
| int_near_voc | addressed | 126 | 98% | 0% | 2% | 100% |
| int_far | addressed | 126 | 82% | 1% | 17% | 99% |
| all | | 1386 | | | 16% | 79% |
