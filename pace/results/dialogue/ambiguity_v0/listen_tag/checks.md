# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_ambig_v0_default_tag_lora_listen_tag/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_listen_tag_s0_7176059/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 80 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 40 | 0% (0 / 40) | 100% (40 / 40) | 5% (2 / 40) | – | – | – | – | 0% (0 / 40) | 0 | 16 | 100% (40 / 40) |
| ctx_other | 40 | 2% (1 / 40) | 100% (40 / 40) | 5% (2 / 40) | – | – | – | – | 0% (0 / 40) | 0 | 13 | 100% (40 / 40) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 40 / 40.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 2.7 | – | 2.6 | – | 0.2 | 0.1 | 1.4 | 6 | 2% (1 / 40) | +0.07 | 31% (8 / 26) | – | – |
| ctx_other | 2.7 | – | 2.6 | – | 0.2 | 0.1 | 1.7 | 8 | 2% (1 / 40) | +0.06 | 12% (3 / 26) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 40 | 29 | 0 | 0 | 0 | 11 |
| ctx_other | 40 | 28 | 1 | 0 | 0 | 11 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 40 | 100% (40 / 40) | 0.64 | 0 | 3 | 0% (0 / 40) | 60% (24 / 40) | 0.1 | 6 | 1.4 | 12% (1 / 8) |
| ctx_other | 40 | 100% (40 / 40) | 3.88 | 1 | 0 | 2% (1 / 40) | 68% (27 / 40) | 0.1 | 8 | 1.5 | 50% (20 / 40) |

Flags: no_reply_after_turn1 26, talking_at_turn2_end 14, no_reply_turn2 3, quiet_cap_hit 1

