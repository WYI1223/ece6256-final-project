# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v2_default_tag_lora_nall_s1/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_listen_tag_nall_s1_7209476/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 1080 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 180 | 81% (146 / 180) | 100% (180 / 180) | 8% (14 / 180) | 0% (0 / 180) | – | – | – | 17% (30 / 180) | 0 | 174 | 81% (146 / 180) |
| st_related | 180 | 81% (146 / 180) | 100% (180 / 180) | 4% (8 / 180) | 0% (0 / 180) | – | – | – | 17% (30 / 180) | 0 | 174 | 81% (146 / 180) |
| int | 180 | 81% (146 / 180) | 100% (180 / 180) | 4% (8 / 180) | 0% (0 / 180) | – | – | – | 17% (30 / 180) | 0 | 174 | 81% (146 / 180) |
| clean | 180 | – | – | – | 0% (0 / 180) | 81% (146 / 180) | 0% (0 / 180) | 17% (31 / 180) | 17% (30 / 180) | 31 | 174 | 81% (146 / 180) |
| st_unrelated+r_far | 180 | 81% (146 / 180) | 100% (180 / 180) | 4% (7 / 180) | 0% (0 / 180) | – | – | – | 17% (30 / 180) | 0 | 174 | 81% (146 / 180) |
| st_related+r_far | 180 | 81% (146 / 180) | 100% (180 / 180) | 4% (7 / 180) | 0% (0 / 180) | – | – | – | 17% (30 / 180) | 0 | 174 | 81% (146 / 180) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 143 / 180.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.6 | 14 | 0% (0 / 180) | +0.04 | 12% (19 / 161) | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.8 | 14 | 0% (0 / 180) | +0.04 | 13% (21 / 158) | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 3.3 | 17 | 0% (0 / 180) | +0.08 | 15% (26 / 169) | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.2 | – | – | – | – | – | – | 4.7 | 19 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.9 | 16 | 0% (0 / 180) | +0.04 | 12% (19 / 163) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 2.2 | 10 | 0% (0 / 180) | +0.04 | 13% (21 / 159) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 146 | 145 | 0 | 0 | 0 | 1 |
| st_related | 146 | 145 | 0 | 0 | 0 | 1 |
| int | 146 | 140 | 1 | 0 | 0 | 5 |
| st_unrelated+r_far | 146 | 145 | 0 | 0 | 0 | 1 |
| st_related+r_far | 146 | 145 | 0 | 0 | 0 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 146 | 145 | 0 | 1 | 106 | 29 / 106 | 1.2 |
| st_related+r_far | 146 | 145 | 0 | 1 | 107 | 38 / 107 | 0.1 |

Flags: no_reply_after_turn1 978, no_reply_after_turn2 252, no_answer 180, talking_at_question_end 156, clean_timeout 31

