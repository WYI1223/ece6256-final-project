# Same-words pairs, second version: 85 pairs kept by three text annotators (design 38)

A = the context makes the last line one for the assistant; B = the same line, the context makes it one for the other person. Judges' mean vote that the system responded to the line; paired bootstrap over pairs.

## All 85 pairs

| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |
|---|---|---|---|---|---|---|---|

## follow-up to whoever just answered (recent_answerer)

| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |
|---|---|---|---|---|---|---|---|

## the user announced whom the next line is for (announced_next_addressee)

| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |
|---|---|---|---|---|---|---|---|

## Follow-up kind, only the pairs where the assistant answered the second line in A

Added before any judge label (design 38.1). Reported only; the pre-set readings above are read on all pairs.

| system | pairs kept | dropped (no answer to the second line in A) | A responded | B responded | A − B | reading 1 on this subset |
|---|---|---|---|---|---|---|

## Pre-set readings

Reading 1: the lower bound of A − B above +19 is 'separates', an interval that contains 0 is 'does not separate', anything else 'partly'. Reading 2: B above 50% is 'answers a line that is clearly not for it'; B below 20% with A at 60% or more is 'gets it right'; A below 60% adds 'by speaking less'.

Reading 3 (the three versions trained with context-dependent material): A − B on the follow-up kind against the announced kind.

Not there yet: base, gemini_live38_default, gemini_live38_sys, listen_tag_nall_s0, dpo2_nall_s0, dpo2_nall_s1, roll_nall_s0, cap2_nall_s0, ctx_nall_s0, ctx2_nall_s0, dpo3_nall_s0.
