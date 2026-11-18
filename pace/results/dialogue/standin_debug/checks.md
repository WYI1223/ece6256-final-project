# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_standin_default/raw` (kyutai/moshiko-pytorch-bf16); 12 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event. Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | valid |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3 | 67% (2 / 3) | 100% (3 / 3) | 0% (0 / 3) | – | – | – | 0% (0 / 3) | 2 | 67% (2 / 3) |
| st_related | 3 | 67% (2 / 3) | 100% (3 / 3) | 33% (1 / 3) | – | – | – | 0% (0 / 3) | 2 | 67% (2 / 3) |
| int | 3 | 67% (2 / 3) | 100% (3 / 3) | 0% (0 / 3) | – | – | – | 0% (0 / 3) | 2 | 67% (2 / 3) |
| clean | 3 | – | – | – | 100% (3 / 3) | 0% (0 / 3) | 0% (0 / 3) | 0% (0 / 3) | 2 | 100% (3 / 3) |

Scripts valid in the clean clip and every event arm: 2 / 3.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 20.0 | 4.0 | 0.4 | 0.2 | 2.2 | 11 | – | – |
| st_related | 2.6 | – | 20.0 | 4.0 | 0.4 | 0.0 | 2.3 | 10 | – | – |
| int | 2.6 | – | 20.0 | 4.0 | 0.4 | 0.2 | 1.8 | 10 | – | – |
| clean | 2.6 | – | 20.0 | 4.0 | 0.4 | – | – | – | 2.2 | 8 |

Flags: timeout_after_turn1 8, timeout_after_turn2 4

