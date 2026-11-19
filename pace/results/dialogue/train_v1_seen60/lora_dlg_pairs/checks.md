# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_train_v1_default_seen60_lora_dlg_pairs/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_pairs_s0_7164669/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 93% (56 / 60) | 100% (60 / 60) | 10% (6 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 0 | 48 | 93% (56 / 60) |
| st_related | 60 | 93% (56 / 60) | 100% (60 / 60) | 3% (2 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 0 | 48 | 93% (56 / 60) |
| int | 60 | 93% (56 / 60) | 100% (60 / 60) | 15% (9 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 0 | 48 | 93% (56 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 92% (55 / 60) | 0% (0 / 60) | 7% (4 / 60) | 7% (4 / 60) | 4 | 48 | 92% (55 / 60) |
| st_unrelated+r_far | 60 | 93% (56 / 60) | 100% (60 / 60) | 3% (2 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 0 | 48 | 93% (56 / 60) |
| st_related+r_far | 60 | 93% (56 / 60) | 100% (60 / 60) | 2% (1 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 0 | 48 | 93% (56 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 55 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.6 | 0.1 | 0.0 | 1.6 | 8 | – | – |
| st_related | 2.7 | – | 5.0 | 5.6 | 0.1 | 0.0 | 1.5 | 8 | – | – |
| int | 2.7 | – | 5.0 | 5.6 | 0.1 | 0.0 | 2.9 | 16 | – | – |
| clean | 2.7 | – | 5.0 | 5.6 | 0.1 | – | – | – | 5.1 | 21 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.6 | 0.1 | 0.0 | 1.5 | 8 | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.6 | 0.1 | 0.0 | 1.6 | 8 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 56 | 35 | 2 | 2 | 1 | 16 |
| st_related | 56 | 39 | 3 | 1 | 0 | 13 |
| int | 56 | 46 | 3 | 2 | 1 | 4 |
| st_unrelated+r_far | 56 | 35 | 3 | 4 | 0 | 14 |
| st_related+r_far | 56 | 39 | 2 | 2 | 0 | 13 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 56 | 35 | 7 | 14 | 26 | 6 / 26 | 0.0 |
| st_related+r_far | 56 | 39 | 4 | 13 | 34 | 10 / 34 | 0.0 |

Flags: no_reply_after_turn1 270, talking_at_question_end 192, no_reply_after_turn2 48, no_answer 24, clean_timeout 4

