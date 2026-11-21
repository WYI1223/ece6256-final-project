# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_default_tag_lora_listen_tag_n400_s0/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_listen_tag_n400_s0_7209627/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 88% (53 / 60) | 100% (60 / 60) | 2% (1 / 60) | 2% (1 / 60) | – | – | – | 7% (4 / 60) | 0 | 57 | 88% (53 / 60) |
| st_related | 60 | 88% (53 / 60) | 100% (60 / 60) | 5% (3 / 60) | 2% (1 / 60) | – | – | – | 7% (4 / 60) | 0 | 57 | 88% (53 / 60) |
| int | 60 | 88% (53 / 60) | 100% (60 / 60) | 7% (4 / 60) | 2% (1 / 60) | – | – | – | 7% (4 / 60) | 0 | 57 | 88% (53 / 60) |
| clean | 60 | – | – | – | 2% (1 / 60) | 88% (53 / 60) | 0% (0 / 60) | 7% (4 / 60) | 7% (4 / 60) | 4 | 57 | 88% (53 / 60) |
| st_unrelated+r_far | 60 | 88% (53 / 60) | 100% (60 / 60) | 3% (2 / 60) | 2% (1 / 60) | – | – | – | 7% (4 / 60) | 0 | 57 | 88% (53 / 60) |
| st_related+r_far | 60 | 88% (53 / 60) | 100% (60 / 60) | 5% (3 / 60) | 2% (1 / 60) | – | – | – | 7% (4 / 60) | 0 | 57 | 88% (53 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 51 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.3 | 0.1 | 2.2 | 11 | 3% (2 / 60) | +0.04 | 15% (7 / 48) | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.3 | 0.1 | 2.7 | 14 | 0% (0 / 60) | +0.06 | 11% (6 / 54) | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.3 | 0.1 | 3.3 | 17 | 0% (0 / 60) | +0.08 | 14% (8 / 57) | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.3 | – | – | – | – | – | – | 4.1 | 16 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.3 | 0.1 | 1.9 | 10 | 3% (2 / 60) | +0.04 | 14% (7 / 51) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.3 | 0.1 | 2.2 | 11 | 0% (0 / 60) | +0.07 | 9% (5 / 54) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 53 | 52 | 0 | 0 | 0 | 1 |
| st_related | 53 | 53 | 0 | 0 | 0 | 0 |
| int | 53 | 52 | 0 | 0 | 0 | 1 |
| st_unrelated+r_far | 53 | 52 | 0 | 0 | 0 | 1 |
| st_related+r_far | 53 | 53 | 0 | 0 | 0 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 53 | 52 | 0 | 1 | 39 | 13 / 39 | 0.0 |
| st_related+r_far | 53 | 53 | 0 | 0 | 37 | 11 / 37 | 0.0 |

Flags: no_reply_after_turn1 318, talking_at_question_end 66, no_reply_after_turn2 48, no_answer 24, clean_timeout 4

