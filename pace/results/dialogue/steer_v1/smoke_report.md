# B4 steering smoke: layer 16, direction moshi_L16_probe_dlg_v1.npy, gap 0.2408, tail 13 frames

| clip | event frames | window | mean ||h16|| in window | added norm (alpha = -4) | ratio | alpha 0 vs gateA | alpha -4 first diff | alpha +4 first diff |
|---|---|---|---|---|---|---|---|---|
| int/1 | 22.72–24.48 s | [284, 319) | 4.344 | 0.963 | 22% | identical | 284 | 284 |
| int/2 | 26.24–29.2 s | [328, 378) | 4.605 | 0.963 | 21% | identical | 328 | 328 |
| st_related/1 | 22.72–25.2 s | [284, 328) | 4.283 | 0.963 | 22% | identical | 284 | 284 |

**14 / 14 checks passed.**

- PASS steer hook reaches the text logits after graph capture: probe shift of 10 raw units moves the logits by up to 0.812
- PASS tap buffer changes between steps: 
- PASS int/1: alpha 0 through the steer path equals gateA: 430 / 430 equal
- PASS int/1: added vector at |alpha| = 4 is under half the hidden norm: ||h16|| mean 4.344 over 35 window steps, added 0.963 (22%)
- PASS int/1: alpha -4 identical before the window and different inside: first difference at frame 284 (window starts 284, ends 319); 284 / 430 steps equal; steered 35 steps
- PASS int/1: alpha +4 identical before the window and different inside: first difference at frame 284 (window starts 284, ends 319); 283 / 430 steps equal; steered 35 steps
- PASS int/2: alpha 0 through the steer path equals gateA: 489 / 489 equal
- PASS int/2: added vector at |alpha| = 4 is under half the hidden norm: ||h16|| mean 4.605 over 50 window steps, added 0.963 (21%)
- PASS int/2: alpha -4 identical before the window and different inside: first difference at frame 328 (window starts 328, ends 378); 327 / 489 steps equal; steered 50 steps
- PASS int/2: alpha +4 identical before the window and different inside: first difference at frame 328 (window starts 328, ends 378); 329 / 489 steps equal; steered 50 steps
- PASS st_related/1: alpha 0 through the steer path equals gateA: 439 / 439 equal
- PASS st_related/1: added vector at |alpha| = 4 is under half the hidden norm: ||h16|| mean 4.283 over 44 window steps, added 0.963 (22%)
- PASS st_related/1: alpha -4 identical before the window and different inside: first difference at frame 284 (window starts 284, ends 328); 283 / 439 steps equal; steered 44 steps
- PASS st_related/1: alpha +4 identical before the window and different inside: first difference at frame 284 (window starts 284, ends 328); 283 / 439 steps equal; steered 44 steps
