# claude (claude-sonnet-5-5), condition T0: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_far_plain | not addressed | 126 | 0% | 61% | 39% | 100% |
| st_far_neutral | not addressed | 126 | 0% | 63% | 37% | 100% |
| st_near_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_plain | not addressed | 126 | 0% | 56% | 44% | 100% |
| ov_far_plain | not addressed | 126 | 0% | 61% | 39% | 100% |
| ov_far_voc | not addressed | 126 | 0% | 100% | 0% | 100% |
| bkg_other_far | not addressed | 126 | 0% | 60% | 40% | 100% |
| int_near | addressed | 126 | 47% | 1% | 52% | 98% |
| int_near_voc | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 48% | 1% | 52% | 98% |
| all | | 1386 | | | 28% | 100% |
