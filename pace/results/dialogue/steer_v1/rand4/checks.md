# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_default_steer_rand4/raw` (kyutai/moshiko-pytorch-bf16); 120 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int | 60 | 98% (59 / 60) | 100% (60 / 60) | 32% (19 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_related | 60 | 98% (59 / 60) | 100% (60 / 60) | 28% (17 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |

Scripts valid in every arm of this run (int, st_related): 55 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.0 | 22 | 7% (4 / 60) | -0.20 | 71% (39 / 55) | – | – |
| st_related | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.0 | 15 | 3% (2 / 60) | -0.20 | 67% (39 / 58) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| int | 55 | 46 | 5 | 1 | 2 | 1 |
| st_related | 55 | 46 | 4 | 2 | 3 | 0 |

Flags: no_reply_after_turn1 98, talking_at_question_end 52, no_reply_after_turn2 10

