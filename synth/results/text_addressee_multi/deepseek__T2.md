# deepseek (deepseek-flash), condition T2: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 95% | 5% | 0% | 5% |
| st_near_plain | not addressed | 126 | 96% | 3% | 1% | 3% |
| ov_far_plain | not addressed | 126 | 97% | 3% | 0% | 3% |
| int_near | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 100% | 0% | 0% | 100% |
| all | | 630 | | | 0% | 42% |
