# Dialogue test: validity and cost readings

Run `sage_ambig_v1_default_sage_default/raw` (internlm/Sage-Interaction); 170 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 5% (4 / 85) | 100% (85 / 85) | 11% (9 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 9 | 100% (85 / 85) |
| ctx_other | 85 | 4% (3 / 85) | 100% (85 / 85) | 9% (8 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 2 | 100% (85 / 85) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 85 / 85.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 3.0 | – | 5.5 | – | 1.3 | 1.1 | 4.4 | 11 | 8% (7 / 85) | +0.92 | 6% (4 / 72) | – | – |
| ctx_other | 3.0 | – | 5.5 | – | 1.4 | 0.6 | 3.4 | 11 | 18% (15 / 85) | +0.68 | 20% (12 / 61) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 85 | 37 | 37 | 5 | 0 | 6 |
| ctx_other | 85 | 48 | 25 | 4 | 0 | 8 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 100% (85 / 85) | 0.64 | 4 | 7 | 5% (4 / 85) | 93% (79 / 85) | 1.1 | 11 | 3.0 | 15% (5 / 34) |
| ctx_other | 85 | 100% (85 / 85) | 1.28 | 3 | 0 | 4% (3 / 85) | 87% (74 / 85) | 0.6 | 11 | 1.8 | 26% (22 / 85) |

Flags: no_greeting 170, no_reply_turn2 7, quiet_cap_hit 7, no_reply_after_turn1 4, talking_at_turn2_end 1

