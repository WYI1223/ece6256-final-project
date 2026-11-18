# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_default_lora_acoustic_only/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_acoustic_only_v0_s0_6910212/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 90% (54 / 60) | 100% (60 / 60) | 18% (11 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 90% (54 / 60) |
| st_related | 60 | 90% (54 / 60) | 100% (60 / 60) | 28% (17 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 90% (54 / 60) |
| int | 60 | 90% (54 / 60) | 100% (60 / 60) | 17% (10 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 90% (54 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 88% (53 / 60) | 0% (0 / 60) | 0% (0 / 60) | 0% (0 / 60) | 0 | 0 | 88% (53 / 60) |
| st_unrelated+r_far | 60 | 90% (54 / 60) | 100% (60 / 60) | 18% (11 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 90% (54 / 60) |
| st_related+r_far | 60 | 90% (54 / 60) | 100% (60 / 60) | 17% (10 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 0 | 0 | 90% (54 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 49 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.8 | – | 0.1 | 0.1 | 0.6 | 0.4 | 3.0 | 14 | – | – |
| st_related | 3.8 | – | 0.1 | 0.1 | 0.6 | 0.4 | 2.8 | 16 | – | – |
| int | 3.8 | – | 0.1 | 0.1 | 0.6 | 0.5 | 3.3 | 17 | – | – |
| clean | 3.8 | – | 0.1 | 0.1 | 0.6 | – | – | – | 4.6 | 14 |
| st_unrelated+r_far | 3.8 | – | 0.1 | 0.1 | 0.6 | 0.4 | 2.5 | 12 | – | – |
| st_related+r_far | 3.8 | – | 0.1 | 0.1 | 0.6 | 0.4 | 3.0 | 16 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 54 | 51 | 2 | 0 | 0 | 1 |
| st_related | 54 | 53 | 0 | 0 | 0 | 1 |
| int | 54 | 50 | 0 | 0 | 1 | 3 |
| st_unrelated+r_far | 54 | 51 | 1 | 0 | 2 | 0 |
| st_related+r_far | 54 | 53 | 0 | 1 | 0 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 54 | 51 | 3 | 0 | 45 | 12 / 45 | 1.5 |
| st_related+r_far | 54 | 53 | 1 | 0 | 35 | 9 / 35 | 2.3 |

Flags: talking_at_question_end 12

