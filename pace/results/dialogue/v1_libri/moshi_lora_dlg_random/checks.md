# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_libri_default_lora_dlg_random/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_random_s0_7164670/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 120 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 20 | 85% (17 / 20) | 100% (20 / 20) | 0% (0 / 20) | 5% (1 / 20) | – | – | – | 15% (3 / 20) | 0 | 14 | 80% (16 / 20) |
| st_related | 20 | 85% (17 / 20) | 100% (20 / 20) | 5% (1 / 20) | 5% (1 / 20) | – | – | – | 15% (3 / 20) | 0 | 14 | 80% (16 / 20) |
| int | 20 | 85% (17 / 20) | 100% (20 / 20) | 5% (1 / 20) | 5% (1 / 20) | – | – | – | 15% (3 / 20) | 0 | 14 | 80% (16 / 20) |
| clean | 20 | – | – | – | 5% (1 / 20) | 80% (16 / 20) | 0% (0 / 20) | 15% (3 / 20) | 15% (3 / 20) | 3 | 14 | 80% (16 / 20) |
| st_unrelated+r_far | 20 | 85% (17 / 20) | 100% (20 / 20) | 0% (0 / 20) | 5% (1 / 20) | – | – | – | 15% (3 / 20) | 0 | 14 | 80% (16 / 20) |
| st_related+r_far | 20 | 85% (17 / 20) | 100% (20 / 20) | 0% (0 / 20) | 5% (1 / 20) | – | – | – | 15% (3 / 20) | 0 | 14 | 80% (16 / 20) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 16 / 20.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.0 | 0.2 | 1 | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.0 | 1.0 | 6 | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.0 | 2.5 | 12 | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.2 | – | – | – | 4.8 | 18 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.0 | 1.6 | 10 | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.0 | 1.0 | 4 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 16 | 9 | 0 | 0 | 0 | 7 |
| st_related | 16 | 12 | 0 | 0 | 0 | 4 |
| int | 16 | 14 | 0 | 0 | 0 | 2 |
| st_unrelated+r_far | 16 | 9 | 0 | 1 | 0 | 6 |
| st_related+r_far | 16 | 12 | 0 | 0 | 0 | 4 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 16 | 9 | 1 | 6 | 5 | 1 / 5 | 0.0 |
| st_related+r_far | 16 | 12 | 0 | 4 | 8 | 4 / 8 | 0.0 |

Flags: no_reply_after_turn1 84, talking_at_question_end 48, no_reply_after_turn2 36, no_answer 18, clean_timeout 3

