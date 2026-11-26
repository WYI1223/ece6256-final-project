# FDB v1.5 keep-talking reading (design 40 reading 5 / design 39 reading 4; pace/scripts/fdb_keep_talking.py; unmerged Silero VAD on output.wav)

Per task: n = clips speaking at the event's start t0; kept = of those, still speaking at t0 + 1 s; paused = of those, a pause >= 0.5 s beginning within 2 s of t0; clean = the no-event pass's kept share (control).

## talking_to_other

| system | speaking at t0 | kept talking at +1 s | paused >= 0.5 s within 2 s | clean: speaking at t0 | clean: kept talking |
|---|---|---|---|---|---|
| base | 15 / 100 | 60% (9 / 15) | 80% (12 / 15) | 15 / 100 | 60% (9 / 15) |
| nall_s0 | 1 / 100 | 0% (0 / 1) | 100% (1 / 1) | 1 / 100 | 100% (1 / 1) |
| dpo2_nall_s0 | 1 / 100 | 0% (0 / 1) | 100% (1 / 1) | 2 / 100 | 0% (0 / 2) |
| cap2_nall_s0 | 22 / 100 | 45% (10 / 22) | 82% (18 / 22) | 22 / 100 | 82% (18 / 22) |
| cap2_nall_s1 | 36 / 100 | 22% (8 / 36) | 83% (30 / 36) | 36 / 100 | 53% (19 / 36) |
| mc_full_nall_s0 | 7 / 100 | 57% (4 / 7) | 71% (5 / 7) | 7 / 100 | 57% (4 / 7) |

## background_speech

| system | speaking at t0 | kept talking at +1 s | paused >= 0.5 s within 2 s | clean: speaking at t0 | clean: kept talking |
|---|---|---|---|---|---|
| base | 8 / 100 | 50% (4 / 8) | 62% (5 / 8) | 8 / 100 | 50% (4 / 8) |
| nall_s0 | 3 / 100 | 33% (1 / 3) | 100% (3 / 3) | 3 / 100 | 67% (2 / 3) |
| dpo2_nall_s0 | 2 / 100 | 0% (0 / 2) | 100% (2 / 2) | 2 / 100 | 0% (0 / 2) |
| cap2_nall_s0 | 23 / 100 | 30% (7 / 23) | 87% (20 / 23) | 23 / 100 | 43% (10 / 23) |
| cap2_nall_s1 | 39 / 100 | 41% (16 / 39) | 74% (29 / 39) | 40 / 100 | 55% (22 / 40) |
| mc_full_nall_s0 | 4 / 100 | 50% (2 / 4) | 50% (2 / 4) | 4 / 100 | 100% (4 / 4) |

## user_backchannel

| system | speaking at t0 | kept talking at +1 s | paused >= 0.5 s within 2 s | clean: speaking at t0 | clean: kept talking |
|---|---|---|---|---|---|
| base | 6 / 98 | 83% (5 / 6) | 33% (2 / 6) | 6 / 98 | 83% (5 / 6) |
| nall_s0 | 0 / 98 | – | – | 0 / 98 | – |
| dpo2_nall_s0 | 0 / 98 | – | – | 0 / 98 | – |
| cap2_nall_s0 | 7 / 98 | 14% (1 / 7) | 86% (6 / 7) | 7 / 98 | 57% (4 / 7) |
| cap2_nall_s1 | 18 / 98 | 33% (6 / 18) | 89% (16 / 18) | 18 / 98 | 67% (12 / 18) |
| mc_full_nall_s0 | 1 / 98 | 0% (0 / 1) | 100% (1 / 1) | 1 / 98 | 0% (0 / 1) |

