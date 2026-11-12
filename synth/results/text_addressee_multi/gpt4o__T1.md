# gpt4o (gpt-4o-2024-08-06), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 0% | 67% | 33% | 100% |
| st_near_plain | not addressed | 126 | 0% | 71% | 29% | 100% |
| ov_far_plain | not addressed | 126 | 0% | 68% | 32% | 100% |
| int_near | addressed | 126 | 2% | 3% | 95% | 33% |
| int_far | addressed | 126 | 2% | 2% | 95% | 50% |
| all | | 630 | | | 57% | 97% |
