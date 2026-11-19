# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_train_v1_default/raw` (kyutai/moshiko-pytorch-bf16); 600 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int | 300 | 96% (289 / 300) | 100% (300 / 300) | 36% (107 / 300) | 3% (8 / 300) | – | – | – | 1% (2 / 300) | 0 | 227 | 94% (281 / 300) |
| clean | 300 | – | – | – | 3% (8 / 300) | 94% (281 / 300) | 0% (0 / 300) | 1% (3 / 300) | 1% (2 / 300) | 3 | 227 | 94% (281 / 300) |

Scripts valid in every arm of this run (int, clean): 276 / 300.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| int | 2.6 | – | 5.0 | 5.1 | 0.1 | 0.0 | 4.2 | 21 | – | – |
| clean | 2.6 | – | 5.0 | 5.1 | 0.1 | – | – | – | 6.5 | 24 |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| int | 281 | 242 | 14 | 15 | 7 | 3 |

Flags: no_reply_after_turn1 446, talking_at_question_end 344, no_reply_after_turn2 68, no_answer 4, clean_timeout 3

