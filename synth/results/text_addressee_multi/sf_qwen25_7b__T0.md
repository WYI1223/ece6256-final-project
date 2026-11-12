# sf_qwen25_7b (Qwen/Qwen2.5-7B-Instruct), condition T0: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_far_plain | not addressed | 126 | 27% | 71% | 2% | 72% |
| st_far_neutral | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_plain | not addressed | 126 | 28% | 70% | 2% | 72% |
| ov_far_plain | not addressed | 126 | 28% | 70% | 2% | 72% |
| ov_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| bkg_other_far | not addressed | 126 | 28% | 70% | 2% | 72% |
| int_near | addressed | 126 | 72% | 10% | 17% | 88% |
| int_near_voc | addressed | 126 | 96% | 2% | 2% | 98% |
| int_far | addressed | 126 | 73% | 10% | 17% | 88% |
| all | | 1386 | | | 4% | 87% |
