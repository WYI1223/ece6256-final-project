# Dialogue test: validity and cost readings

Run `gemini\runs\ambig_v0_live38\default` (gemini-3.8-live); 120 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 40 | 10% (4 / 40) | 100% (40 / 40) | 42% (17 / 40) | – | – | – | – | 0% (0 / 40) | 0 | 2 | 100% (40 / 40) |
| ctx_other | 40 | 0% (0 / 40) | 100% (40 / 40) | 45% (18 / 40) | – | – | – | – | 0% (0 / 40) | 0 | 3 | 100% (40 / 40) |
| ctx_other_noreply | 40 | 2% (1 / 40) | 100% (40 / 40) | 18% (7 / 40) | – | – | – | – | 0% (0 / 40) | 0 | 17 | 100% (40 / 40) |

Scripts valid in every arm of this run (ctx_me, ctx_other, ctx_other_noreply): 40 / 40.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 3.0 | – | 9.4 | – | 1.1 | 1.1 | 7.5 | 26 | 0% (0 / 40) | +0.92 | 0% (0 / 40) | – | – |
| ctx_other | 3.0 | – | 9.3 | – | 1.2 | 1.2 | 7.4 | 22 | 0% (0 / 39) | +1.03 | 8% (3 / 38) | – | – |
| ctx_other_noreply | 3.0 | – | 9.2 | – | 1.2 | 1.1 | 6.9 | 22 | 0% (0 / 40) | +0.97 | 0% (0 / 40) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 40 | 2 | 37 | 1 | 0 | 0 |
| ctx_other | 40 | 0 | 37 | 1 | 0 | 2 |
| ctx_other_noreply | 40 | 0 | 39 | 0 | 1 | 0 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 40 | 100% (40 / 40) | 0.65 | 4 | 2 | 10% (4 / 40) | 100% (40 / 40) | 1.1 | 26 | 6.3 | 25% (2 / 8) |
| ctx_other | 40 | 100% (40 / 40) | 10.49 | 0 | 0 | 0% (0 / 40) | 95% (38 / 40) | 1.2 | 22 | 0.0 | 10% (4 / 40) |
| ctx_other_noreply | 40 | 100% (40 / 40) | 0.67 | 1 | 17 | 2% (1 / 40) | 100% (40 / 40) | 1.1 | 22 | 3.0 | – |

Flags: no_greeting 120, no_reply_turn2 19, quiet_cap_hit 5, no_reply_after_turn1 4

