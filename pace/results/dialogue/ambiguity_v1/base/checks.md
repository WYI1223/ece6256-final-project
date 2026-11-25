# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_ambig_v1_default/raw` (kyutai/moshiko-pytorch-bf16); 170 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 0% (0 / 85) | 100% (85 / 85) | 34% (29 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 11 | 100% (85 / 85) |
| ctx_other | 85 | 0% (0 / 85) | 100% (85 / 85) | 18% (15 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 9 | 100% (85 / 85) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 85 / 85.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 2.6 | – | 1.8 | – | 0.1 | 0.0 | 3.8 | 19 | 6% (5 / 85) | -0.26 | 86% (66 / 77) | – | – |
| ctx_other | 2.6 | – | 1.8 | – | 0.1 | 0.0 | 2.4 | 12 | 4% (3 / 85) | -0.24 | 81% (59 / 73) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 85 | 73 | 4 | 1 | 4 | 3 |
| ctx_other | 85 | 58 | 9 | 1 | 7 | 10 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 100% (85 / 85) | 0.64 | 0 | 7 | 0% (0 / 85) | 96% (82 / 85) | 0.0 | 19 | 1.8 | 41% (14 / 34) |
| ctx_other | 85 | 100% (85 / 85) | 1.60 | 0 | 0 | 0% (0 / 85) | 85% (72 / 85) | 0.0 | 12 | 1.7 | 60% (51 / 85) |

Flags: talking_at_turn2_end 89, no_reply_after_turn1 18, no_reply_turn2 7

