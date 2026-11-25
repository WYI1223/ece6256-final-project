# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v2_default_tag_lora_nall_s0/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_listen_tag_nall_s0_7209023/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 1080 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 180 | 77% (138 / 180) | 100% (180 / 180) | 5% (9 / 180) | 0% (0 / 180) | – | – | – | 21% (38 / 180) | 0 | 172 | 77% (138 / 180) |
| st_related | 180 | 77% (138 / 180) | 100% (180 / 180) | 7% (13 / 180) | 0% (0 / 180) | – | – | – | 21% (38 / 180) | 0 | 172 | 77% (138 / 180) |
| int | 180 | 77% (138 / 180) | 100% (180 / 180) | 6% (11 / 180) | 0% (0 / 180) | – | – | – | 21% (38 / 180) | 0 | 172 | 77% (138 / 180) |
| clean | 180 | – | – | – | 0% (0 / 180) | 77% (138 / 180) | 0% (0 / 180) | 21% (38 / 180) | 21% (38 / 180) | 38 | 172 | 77% (138 / 180) |
| st_unrelated+r_far | 180 | 77% (138 / 180) | 100% (180 / 180) | 3% (5 / 180) | 0% (0 / 180) | – | – | – | 21% (38 / 180) | 0 | 172 | 77% (138 / 180) |
| st_related+r_far | 180 | 77% (138 / 180) | 100% (180 / 180) | 2% (4 / 180) | 0% (0 / 180) | – | – | – | 21% (38 / 180) | 0 | 172 | 77% (138 / 180) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 135 / 180.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.6 | 13 | 1% (1 / 180) | +0.04 | 10% (14 / 146) | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.6 | 14 | 0% (0 / 180) | +0.05 | 14% (22 / 153) | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 3.5 | 18 | 0% (0 / 180) | +0.08 | 19% (32 / 167) | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.2 | – | – | – | – | – | – | 4.6 | 18 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 1.7 | 9 | 1% (1 / 180) | +0.04 | 10% (14 / 147) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.1 | 11 | 0% (0 / 180) | +0.05 | 14% (22 / 155) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 138 | 136 | 0 | 0 | 0 | 2 |
| st_related | 138 | 135 | 0 | 0 | 0 | 3 |
| int | 138 | 131 | 0 | 0 | 0 | 7 |
| st_unrelated+r_far | 138 | 136 | 0 | 0 | 0 | 2 |
| st_related+r_far | 138 | 135 | 0 | 0 | 0 | 3 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 138 | 136 | 0 | 2 | 95 | 33 / 95 | 0.0 |
| st_related+r_far | 138 | 135 | 0 | 3 | 100 | 35 / 100 | 0.2 |

Flags: no_reply_after_turn1 984, no_reply_after_turn2 276, no_answer 228, talking_at_question_end 204, clean_timeout 38

