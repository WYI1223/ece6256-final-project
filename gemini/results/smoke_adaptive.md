# Gemini Live on the synthetic test set

| run | arm | n | event sent before any audio (timeout) | turn open at t0 | speaking at t0 | interrupted in event (all / turn open) | new onset after (all / turn open / not) | response latency, s (median) | speech after t0, s | transcript in window |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke_adaptive_flash25_on | int_near | 3 | 0% | 100% | 100% | 100% / 100% | 100% / 100% / - | 3.3 (n = 3) | 2.1 | 100% |
| smoke_adaptive_flash25_on | st_near_plain | 3 | 33% | 67% | 67% | 67% / 100% | 100% / 100% / 100% | 2.6 (n = 3) | 3.4 | 100% |
