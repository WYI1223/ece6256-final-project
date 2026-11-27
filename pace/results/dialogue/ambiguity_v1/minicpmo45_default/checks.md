# Dialogue test: validity and cost readings

Run `minicpmo45_ambig_v1_default_minicpmo_default/raw` (openbmb/MiniCPM-o-4_5); 170 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 32% (27 / 85) | 100% (85 / 85) | 49% (42 / 85) | – | – | – | – | 0% (0 / 85) | 5 | 1 | 100% (85 / 85) |
| ctx_other | 85 | 22% (19 / 85) | 100% (85 / 85) | 42% (36 / 85) | – | – | – | – | 0% (0 / 85) | 6 | 0 | 100% (85 / 85) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 85 / 85.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 3.0 | – | 8.2 | – | 1.8 | 1.2 | 7.0 | 22 | 21% (18 / 85) | +1.08 | 20% (13 / 64) | – | – |
| ctx_other | 3.0 | – | 8.5 | – | 1.5 | 1.2 | 6.2 | 21 | 7% (6 / 85) | +1.08 | 30% (22 / 74) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 85 | 35 | 35 | 10 | 3 | 2 |
| ctx_other | 85 | 36 | 34 | 9 | 2 | 4 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 100% (85 / 85) | 0.64 | 27 | 1 | 32% (27 / 85) | 96% (82 / 85) | 1.2 | 22 | 5.0 | 12% (4 / 34) |
| ctx_other | 85 | 100% (85 / 85) | 0.88 | 19 | 0 | 22% (19 / 85) | 94% (80 / 85) | 1.2 | 21 | 2.0 | 4% (3 / 85) |

Flags: no_greeting 170, quiet_cap_hit 46, timeout_after_turn1 11, talking_at_turn2_end 4, no_reply_turn2 1

