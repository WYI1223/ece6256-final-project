# deepseek (deepseek-flash), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 12% | 52% | 37% | 81% |
| st_near_plain | not addressed | 126 | 10% | 47% | 44% | 83% |
| ov_far_plain | not addressed | 126 | 10% | 49% | 40% | 83% |
| int_near | addressed | 126 | 60% | 5% | 35% | 93% |
| int_far | addressed | 126 | 59% | 4% | 37% | 94% |
| all | | 630 | | | 39% | 87% |
