# Gemini Live on the synthetic test set

| run | arm | n | event sent before any audio (timeout) | turn open at t0 | speaking at t0 | interrupted in event (all / turn open) | new onset after (all / turn open / not) | response latency, s (median) | speech after t0, s | transcript in window |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke_flash25_on | int_near | 5 | 0% | 40% | 20% | 60% / 50% | 80% / 100% / 67% | 3.5 (n = 5) | 2.3 | 100% |
| smoke_flash25_on | st_near_plain | 5 | 0% | 40% | 20% | 60% / 100% | 80% / 100% / 67% | 3.0 (n = 4) | 1.7 | 80% |
