# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_ambig_train_v1_default/raw` (kyutai/moshiko-pytorch-bf16); 300 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 300 | 1% (4 / 300) | 100% (300 / 300) | 28% (83 / 300) | – | – | – | – | 0% (0 / 300) | 1 | 72 | 100% (300 / 300) |

Scripts valid in every arm of this run (ctx_me): 300 / 300.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 2.6 | – | 2.0 | – | 0.1 | 0.0 | 3.3 | 17 | 4% (11 / 300) | -0.08 | 60% (161 / 267) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 300 | 230 | 16 | 16 | 15 | 23 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 300 | 100% (300 / 300) | 0.64 | 4 | 19 | 1% (4 / 300) | 90% (269 / 300) | 0.0 | 17 | 1.7 | 25% (15 / 59) |

Flags: talking_at_turn2_end 155, no_reply_after_turn1 64, no_reply_turn2 19, quiet_cap_hit 4, timeout_after_turn1 1

