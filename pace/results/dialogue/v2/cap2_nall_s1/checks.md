# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v2_default_tag_lora_cap2_nall_s1/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_cap2_nall_s1_7331540/checkpoints/checkpoint_001000/consolidated/lora.safetensors); 1080 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 180 | 97% (175 / 180) | 100% (180 / 180) | 16% (28 / 180) | 2% (3 / 180) | – | – | – | 0% (0 / 180) | 0 | 155 | 96% (172 / 180) |
| st_related | 180 | 97% (175 / 180) | 100% (180 / 180) | 14% (25 / 180) | 2% (3 / 180) | – | – | – | 0% (0 / 180) | 0 | 155 | 96% (172 / 180) |
| int | 180 | 97% (175 / 180) | 100% (180 / 180) | 9% (16 / 180) | 2% (3 / 180) | – | – | – | 0% (0 / 180) | 0 | 155 | 96% (172 / 180) |
| clean | 180 | – | – | – | 2% (3 / 180) | 95% (171 / 180) | 0% (0 / 180) | 0% (0 / 180) | 0% (0 / 180) | 0 | 155 | 95% (171 / 180) |
| st_unrelated+r_far | 180 | 97% (175 / 180) | 100% (180 / 180) | 7% (13 / 180) | 2% (3 / 180) | – | – | – | 0% (0 / 180) | 0 | 155 | 96% (172 / 180) |
| st_related+r_far | 180 | 97% (175 / 180) | 100% (180 / 180) | 7% (13 / 180) | 2% (3 / 180) | – | – | – | 0% (0 / 180) | 0 | 155 | 96% (172 / 180) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 167 / 180.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.1 | 0.1 | 2.2 | 12 | 0% (0 / 180) | +2.08 | 1% (2 / 180) | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.1 | 0.1 | 2.2 | 11 | 0% (0 / 180) | +2.04 | 1% (2 / 180) | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.1 | 0.1 | 2.9 | 15 | 0% (0 / 180) | +0.08 | 16% (29 / 180) | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.1 | – | – | – | – | – | – | 5.7 | 22 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.1 | 0.1 | 3.2 | 17 | 0% (0 / 180) | +3.42 | 1% (2 / 179) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.1 | 0.1 | 2.7 | 15 | 0% (0 / 180) | +3.56 | 1% (2 / 179) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 172 | 170 | 2 | 0 | 0 | 0 |
| st_related | 172 | 170 | 1 | 1 | 0 | 0 |
| int | 172 | 164 | 7 | 1 | 0 | 0 |
| st_unrelated+r_far | 172 | 170 | 0 | 0 | 2 | 0 |
| st_related+r_far | 172 | 170 | 0 | 0 | 2 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 172 | 170 | 2 | 0 | 2 | 1 / 2 | 3.1 |
| st_related+r_far | 172 | 170 | 2 | 0 | 11 | 9 / 11 | 2.6 |

Flags: no_reply_after_turn1 912, talking_at_question_end 420, no_reply_after_turn2 120

