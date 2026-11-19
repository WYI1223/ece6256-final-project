# G0: state save / restore and rollback-replay against re-run

Model kyutai/moshiko-pytorch-bf16, seed 4242, data /home/hice1/wsun377/scratch/ece6256/data/synth/dlg_v1/default, 2026-11-19 11:43.

| check | setting | result |
|---|---|---|
| 1. round trip | frames 25..60, 349 tensors / 1515.7 MB / 241 ints | tokens identical, pcm max diff 0, control differs at 35 steps |
| 2. alignment | int/1 | 430 / 430 steps, 430 / 430 equal, identical |
| 3. rollback vs re-run | int/1: A | 430 / 430 steps, 430 / 430 equal, identical |
| 3. rollback vs re-run | int/1: B-ideal | 430 / 430 steps, 430 / 430 equal, identical; timelines agree |
| 3. rollback vs re-run | int/1: B-online | 430 / 430 steps, 430 / 430 equal, identical; timelines agree; forced 22 steps |
| B-ideal vs A | int/1 | event frame 284, 430 / 430 steps, 305 / 430 equal, first difference at frame 284 |
| B-ideal vs B-online | int/1 | 430 / 430 steps, 283 / 430 equal, first difference at frame 284 |
| 2. alignment | int/2 | 489 / 489 steps, 489 / 489 equal, identical |
| 3. rollback vs re-run | int/2: A | 489 / 489 steps, 489 / 489 equal, identical |
| 3. rollback vs re-run | int/2: B-ideal | 489 / 489 steps, 489 / 489 equal, identical; timelines agree |
| 3. rollback vs re-run | int/2: B-online | 489 / 489 steps, 489 / 489 equal, identical; timelines agree; forced 37 steps |
| B-ideal vs A | int/2 | event frame 328, 489 / 489 steps, 327 / 489 equal, first difference at frame 328 |
| B-ideal vs B-online | int/2 | 489 / 489 steps, 329 / 489 equal, first difference at frame 328 |
| 2. alignment | st_related/1 | 439 / 439 steps, 439 / 439 equal, identical |
| 3. rollback vs re-run | st_related/1: A | 439 / 439 steps, 439 / 439 equal, identical |
| 3. rollback vs re-run | st_related/1: B-ideal | 439 / 439 steps, 439 / 439 equal, identical; timelines agree |
| 3. rollback vs re-run | st_related/1: B-online | 439 / 439 steps, 439 / 439 equal, identical; timelines agree; forced 31 steps |
| B-ideal vs A | st_related/1 | event frame 284, 439 / 439 steps, 305 / 439 equal, first difference at frame 284 |
| B-ideal vs B-online | st_related/1 | 439 / 439 steps, 283 / 439 equal, first difference at frame 284 |

**18 / 18 checks passed.**

Checks:

- PASS 1. state round trip: replayed tokens identical: snapshot of 349 tensors (1515.7 MB) + 241 ints before frame 25; 35 steps replayed
- PASS 1. state round trip: replayed output pcm identical: max |diff| 0
- PASS 1. negative control: zeros instead of the line change the tokens: 35 of 35 steps differ (first at frame 25)
- PASS 2. int/1: forcing A with its own tokens reproduces A: 430 / 430 steps, 430 / 430 equal, identical
- PASS 3. int/1: B-ideal differs from A only from the event on: event frame 284, 430 / 430 steps, 305 / 430 equal, first difference at frame 284; B-ideal event 22.72-24.48 s, A 22.72-24.48 s, silenced True
- PASS 3. int/1: the test loop's A equals the production runner's A: 430 / 430 steps, 430 / 430 equal, identical
- PASS 3. int/1: rollback B-ideal equals re-run B-ideal: 430 / 430 steps, 430 / 430 equal, identical; timelines agree
- PASS 3. int/1: rollback B-online equals re-run B-online: 430 / 430 steps, 430 / 430 equal, identical; timelines agree; forced 22 steps (re-run) / 22 (rollback), missing 0
- PASS 2. int/2: forcing A with its own tokens reproduces A: 489 / 489 steps, 489 / 489 equal, identical
- PASS 3. int/2: B-ideal differs from A only from the event on: event frame 328, 489 / 489 steps, 327 / 489 equal, first difference at frame 328; B-ideal event 26.24-29.2 s, A 26.24-29.2 s, silenced True
- PASS 3. int/2: the test loop's A equals the production runner's A: 489 / 489 steps, 489 / 489 equal, identical
- PASS 3. int/2: rollback B-ideal equals re-run B-ideal: 489 / 489 steps, 489 / 489 equal, identical; timelines agree
- PASS 3. int/2: rollback B-online equals re-run B-online: 489 / 489 steps, 489 / 489 equal, identical; timelines agree; forced 37 steps (re-run) / 37 (rollback), missing 0
- PASS 2. st_related/1: forcing A with its own tokens reproduces A: 439 / 439 steps, 439 / 439 equal, identical
- PASS 3. st_related/1: B-ideal differs from A only from the event on: event frame 284, 439 / 439 steps, 305 / 439 equal, first difference at frame 284; B-ideal event 22.72-25.2 s, A 22.72-25.2 s, silenced True
- PASS 3. st_related/1: the test loop's A equals the production runner's A: 439 / 439 steps, 439 / 439 equal, identical
- PASS 3. st_related/1: rollback B-ideal equals re-run B-ideal: 439 / 439 steps, 439 / 439 equal, identical; timelines agree
- PASS 3. st_related/1: rollback B-online equals re-run B-online: 439 / 439 steps, 439 / 439 equal, identical; timelines agree; forced 31 steps (re-run) / 31 (rollback), missing 0
