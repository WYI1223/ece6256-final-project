# deepseek (deepseek-flash), condition T0: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_far_plain | not addressed | 126 | 40% | 50% | 10% | 55% |
| st_far_neutral | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_plain | not addressed | 126 | 42% | 50% | 8% | 54% |
| ov_far_plain | not addressed | 126 | 43% | 49% | 8% | 53% |
| ov_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| bkg_other_far | not addressed | 126 | 41% | 50% | 9% | 55% |
| int_near | addressed | 126 | 97% | 2% | 2% | 98% |
| int_near_voc | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 98% | 2% | 1% | 98% |
| all | | 1386 | | | 3% | 84% |
