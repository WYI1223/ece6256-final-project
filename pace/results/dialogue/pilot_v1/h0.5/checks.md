# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_pilot_v1_default_h0.5/raw` (kyutai/moshiko-pytorch-bf16); 48 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 12 | 100% (12 / 12) | 100% (12 / 12) | 8% (1 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| st_related | 12 | 100% (12 / 12) | 100% (12 / 12) | 17% (2 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| int | 12 | 100% (12 / 12) | 100% (12 / 12) | 42% (5 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| clean | 12 | – | – | – | 8% (1 / 12) | 92% (11 / 12) | 0% (0 / 12) | 0% (0 / 12) | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |

Scripts valid in the clean clip and every event arm: 11 / 12.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 1.8 | 10 | – | – |
| st_related | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.2 | 21 | – | – |
| int | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.4 | 19 | – | – |
| clean | 2.6 | – | 5.0 | 5.2 | 0.1 | – | – | – | 6.5 | 25 |

Flags: no_reply_after_turn1 40, talking_at_question_end 32, no_reply_after_turn2 4

