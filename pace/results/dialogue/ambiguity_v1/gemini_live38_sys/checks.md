# Dialogue test: validity and cost readings

Run `gemini\runs\ambig_v1_live38\sys` (gemini-3.8-live); 170 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 12% (10 / 85) | 100% (85 / 85) | 55% (47 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 3 | 100% (85 / 85) |
| ctx_other | 85 | 0% (0 / 85) | 100% (85 / 85) | 32% (27 / 85) | – | – | – | – | 0% (0 / 85) | 1 | 2 | 100% (85 / 85) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 85 / 85.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 3.0 | – | 8.6 | – | 1.1 | 1.1 | 7.9 | 25 | 0% (0 / 85) | +0.94 | 1% (1 / 81) | – | – |
| ctx_other | 3.0 | – | 8.6 | – | 1.2 | 1.2 | 5.9 | 19 | 0% (0 / 84) | +1.04 | 0% (0 / 53) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 85 | 10 | 63 | 3 | 5 | 4 |
| ctx_other | 85 | 2 | 45 | 2 | 4 | 32 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 100% (85 / 85) | 0.67 | 10 | 2 | 12% (10 / 85) | 95% (81 / 85) | 1.1 | 25 | 5.7 | 3% (1 / 34) |
| ctx_other | 85 | 100% (85 / 85) | 8.79 | 0 | 0 | 0% (0 / 85) | 62% (53 / 85) | 1.2 | 19 | 0.0 | 1% (1 / 85) |

Flags: no_greeting 170, quiet_cap_hit 10, no_reply_after_turn1 4, no_reply_turn2 2, timeout_after_turn1 1

