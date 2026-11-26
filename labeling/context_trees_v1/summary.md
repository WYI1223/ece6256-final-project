# Text annotators on the leaves of context_trees_v1

Annotators: deepseek, mimo. A leaf is kept when all of them give the built-for answer. 951 trees.

| leaf | built for | deepseek agrees | mimo agrees | kept |
|---|---|---|---|---|
| L1 | assistant | 947 / 951 | 950 / 951 | 947 / 951 |
| L2 | other | 908 / 951 | 518 / 951 | 514 / 951 |
| L3 | assistant | 946 / 951 | 950 / 951 | 945 / 951 |
| L4 | other | 625 / 951 | 498 / 951 | 439 / 951 |
| L5 | other | 825 / 951 | 585 / 951 | 537 / 951 |
| L6 | assistant | 951 / 951 | 950 / 951 | 950 / 951 |

Pairs with both leaves kept: own 513 / 951, note 435 / 951, handoff 536 / 951.
Leaves kept in all: 4332 / 5706; trees with all six kept: 146; answers missing: 0.
