# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_default_tag_lora_dpo_nall_s1/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_dpo_nall_s1_7270820/checkpoints/checkpoint_001000/consolidated/lora.safetensors); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 68% (41 / 60) | 100% (60 / 60) | 3% (2 / 60) | 0% (0 / 60) | – | – | – | 32% (19 / 60) | 0 | 58 | 68% (41 / 60) |
| st_related | 60 | 68% (41 / 60) | 100% (60 / 60) | 2% (1 / 60) | 0% (0 / 60) | – | – | – | 32% (19 / 60) | 0 | 58 | 68% (41 / 60) |
| int | 60 | 68% (41 / 60) | 100% (60 / 60) | 7% (4 / 60) | 0% (0 / 60) | – | – | – | 32% (19 / 60) | 0 | 58 | 68% (41 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 65% (39 / 60) | 0% (0 / 60) | 32% (19 / 60) | 32% (19 / 60) | 19 | 58 | 65% (39 / 60) |
| st_unrelated+r_far | 60 | 68% (41 / 60) | 100% (60 / 60) | 0% (0 / 60) | 0% (0 / 60) | – | – | – | 32% (19 / 60) | 0 | 58 | 68% (41 / 60) |
| st_related+r_far | 60 | 68% (41 / 60) | 100% (60 / 60) | 2% (1 / 60) | 0% (0 / 60) | – | – | – | 32% (19 / 60) | 0 | 58 | 68% (41 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 39 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.1 | 1.8 | 10 | 0% (0 / 60) | +0.05 | 12% (6 / 50) | – | – |
| st_related | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.1 | 1.4 | 8 | 0% (0 / 60) | +0.06 | 15% (7 / 47) | – | – |
| int | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.1 | 3.2 | 17 | 0% (0 / 60) | +0.07 | 22% (12 / 54) | – | – |
| clean | 2.7 | – | 5.0 | 5.1 | 0.2 | – | – | – | – | – | – | 2.9 | 12 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.1 | 1.4 | 6 | 0% (0 / 60) | +0.05 | 12% (6 / 50) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.1 | 1.6 | 8 | 0% (0 / 60) | +0.07 | 14% (7 / 50) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 41 | 41 | 0 | 0 | 0 | 0 |
| st_related | 41 | 40 | 0 | 0 | 0 | 1 |
| int | 41 | 38 | 0 | 0 | 0 | 3 |
| st_unrelated+r_far | 41 | 41 | 0 | 0 | 0 | 0 |
| st_related+r_far | 41 | 40 | 0 | 0 | 0 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 41 | 41 | 0 | 0 | 26 | 9 / 26 | 0.0 |
| st_related+r_far | 41 | 40 | 0 | 1 | 20 | 9 / 20 | 0.0 |

Flags: no_reply_after_turn1 318, no_answer 114, talking_at_question_end 72, no_reply_after_turn2 60, clean_timeout 19

