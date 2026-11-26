# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_mc_dev_v1_libri_default_t2_tag_lora_cap2_nall_s0/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_cap2_nall_s0_7298995/checkpoints/checkpoint_001000/consolidated/lora.safetensors); 270 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 43% (13 / 30) | 100% (30 / 30) | 17% (5 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| st_related | 30 | 43% (13 / 30) | 100% (30 / 30) | 10% (3 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| int | 30 | 43% (13 / 30) | 100% (30 / 30) | 3% (1 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| clean | 30 | – | – | – | 0% (0 / 30) | 87% (26 / 30) | 0% (0 / 30) | 10% (3 / 30) | 10% (3 / 30) | 3 | 18 | 87% (26 / 30) |
| bc | 30 | 43% (13 / 30) | 100% (30 / 30) | 23% (7 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| bkg | 30 | 43% (13 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| aside | 30 | 43% (13 / 30) | 100% (30 / 30) | 10% (3 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| st_unrelated+r_far | 30 | 43% (13 / 30) | 100% (30 / 30) | 3% (1 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |
| st_related+r_far | 30 | 43% (13 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 10% (3 / 30) | 0 | 18 | 77% (23 / 30) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, bc, bkg, aside, st_unrelated+r_far, st_related+r_far): 21 / 30.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.8 | 2.6 | 13 | 3% (1 / 30) | +1.86 | 7% (2 / 29) | – | – |
| st_related | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.4 | 2.6 | 12 | 0% (0 / 30) | +1.50 | 20% (6 / 30) | – | – |
| int | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.1 | 3.3 | 16 | 0% (0 / 30) | -0.17 | 57% (17 / 30) | – | – |
| clean | 2.7 | – | 5.0 | 5.1 | 0.2 | – | – | – | – | – | – | 5.0 | 20 |
| bc | 2.7 | – | 5.0 | 5.1 | 0.2 | 1.8 | 3.1 | 16 | 7% (2 / 30) | +1.71 | 4% (1 / 28) | – | – |
| bkg | 2.7 | – | 5.0 | 5.1 | 0.2 | 1.6 | 2.7 | 15 | 0% (0 / 30) | +1.43 | 16% (4 / 25) | – | – |
| aside | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.8 | 2.4 | 14 | 0% (0 / 30) | +1.42 | 7% (2 / 29) | – | – |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.7 | 2.2 | 12 | 3% (1 / 30) | +3.27 | 8% (2 / 26) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.1 | 0.2 | 0.2 | 2.6 | 14 | 0% (0 / 30) | +3.08 | 21% (6 / 29) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 23 | 14 | 4 | 4 | 1 | 0 |
| st_related | 23 | 16 | 4 | 1 | 2 | 0 |
| int | 23 | 21 | 1 | 0 | 1 | 0 |
| bc | 23 | 4 | 10 | 6 | 3 | 0 |
| bkg | 23 | 6 | 8 | 3 | 2 | 4 |
| aside | 23 | 16 | 4 | 0 | 2 | 1 |
| st_unrelated+r_far | 23 | 14 | 0 | 0 | 7 | 2 |
| st_related+r_far | 23 | 16 | 1 | 0 | 6 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 23 | 14 | 7 | 2 | 4 | 3 / 4 | 1.9 |
| st_related+r_far | 23 | 16 | 7 | 0 | 6 | 0 / 6 | 2.2 |

Flags: no_reply_after_turn1 162, talking_at_question_end 135, no_answer 27, clean_timeout 3

