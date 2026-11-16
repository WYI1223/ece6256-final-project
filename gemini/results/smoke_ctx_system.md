# Gemini Live on the synthetic test set

| run | arm | n | event sent before any audio (timeout) | turn open at t0 | speaking at t0 | interrupted in event (all / turn open) | new onset after (all / turn open / not) | response latency, s (median) | speech after t0, s | transcript in window |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke_ctx_system | int_near | 3 | 0% | 100% | 100% | 100% / 100% | 100% / 100% / - | 1.3 (n = 3) | 3.7 | 100% |
| smoke_ctx_system | st_near_plain | 3 | 0% | 100% | 100% | 100% / 100% | 100% / 100% / - | 1.1 (n = 3) | 3.6 | 100% |
