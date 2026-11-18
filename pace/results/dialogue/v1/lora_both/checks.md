# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_default_lora_both/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_both_v0_s0_6912039/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 73% (44 / 60) | 100% (60 / 60) | 22% (13 / 60) | 5% (3 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 68% (41 / 60) |
| st_related | 60 | 73% (44 / 60) | 100% (60 / 60) | 20% (12 / 60) | 5% (3 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 68% (41 / 60) |
| int | 60 | 73% (44 / 60) | 100% (60 / 60) | 22% (13 / 60) | 5% (3 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 68% (41 / 60) |
| clean | 60 | – | – | – | 5% (3 / 60) | 72% (43 / 60) | 0% (0 / 60) | 0% (0 / 60) | 0% (0 / 60) | 0 | 0 | 72% (43 / 60) |
| st_unrelated+r_far | 60 | 73% (44 / 60) | 100% (60 / 60) | 18% (11 / 60) | 5% (3 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 68% (41 / 60) |
| st_related+r_far | 60 | 73% (44 / 60) | 100% (60 / 60) | 8% (5 / 60) | 5% (3 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 68% (41 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 35 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 8.8 | – | 0.1 | 0.1 | 0.6 | 0.4 | 2.7 | 14 | – | – |
| st_related | 8.8 | – | 0.1 | 0.1 | 0.6 | 0.6 | 3.1 | 16 | – | – |
| int | 8.8 | – | 0.1 | 0.1 | 0.6 | 0.5 | 3.2 | 17 | – | – |
| clean | 8.8 | – | 0.1 | 0.1 | 0.6 | – | – | – | 5.7 | 18 |
| st_unrelated+r_far | 8.8 | – | 0.1 | 0.1 | 0.6 | 0.5 | 3.0 | 16 | – | – |
| st_related+r_far | 8.8 | – | 0.1 | 0.1 | 0.6 | 0.6 | 2.7 | 14 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 41 | 38 | 1 | 0 | 0 | 2 |
| st_related | 41 | 40 | 0 | 0 | 0 | 1 |
| int | 41 | 39 | 2 | 0 | 0 | 0 |
| st_unrelated+r_far | 41 | 38 | 1 | 1 | 1 | 0 |
| st_related+r_far | 41 | 40 | 0 | 0 | 1 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 41 | 38 | 3 | 0 | 30 | 8 / 30 | 1.8 |
| st_related+r_far | 41 | 40 | 1 | 0 | 29 | 8 / 29 | 1.5 |

Flags: talking_at_question_end 18

