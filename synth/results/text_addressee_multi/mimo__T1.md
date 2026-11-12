# mimo (mimo-v2.6-flash), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 16% | 29% | 55% | 65% |
| st_near_plain | not addressed | 126 | 13% | 32% | 56% | 71% |
| ov_far_plain | not addressed | 126 | 13% | 28% | 60% | 69% |
| int_near | addressed | 126 | 87% | 0% | 13% | 100% |
| int_far | addressed | 126 | 88% | 1% | 11% | 99% |
| all | | 630 | | | 39% | 86% |
