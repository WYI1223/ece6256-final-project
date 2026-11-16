# Relevance baseline (Whisper transcript of the event; 126 events; context = last 8 turns + the assistant's words so far)

AUC = P(score of an interruption > score of a side-talk line), 0.5 is chance. `repeat-type` = interruptions matched by the repeat rule, which share no topic words with the context.

| score | negative class | AUC, all | AUC, interruptions with topic words | AUC, repeat-type |
|---|---|---|---|---|
| raw term-frequency cosine | `side_talk_plain` | 0.64 | 0.68 | 0.54 |
| raw term-frequency cosine | `side_talk_vocative` | 0.64 | 0.68 | 0.54 |
| raw term-frequency cosine | `neutral` | 0.80 | 0.84 | 0.72 |
| TF-IDF cosine | `side_talk_plain` | 0.76 | 0.82 | 0.60 |
| TF-IDF cosine | `side_talk_vocative` | 0.79 | 0.85 | 0.66 |
| TF-IDF cosine | `neutral` | 0.81 | 0.87 | 0.69 |

Repeat rule fires on 38 / 126 plain interruptions, 0 plain side-talk lines, 0 neutral lines.

## Repeat rule + TF-IDF cosine

| positive | negative | AUC |
|---|---|---|
| `interrupt` | `side_talk_plain` | 0.88 |
| `interrupt` | `side_talk_vocative` | 0.90 |
| `interrupt` | `neutral` | 0.91 |
| `interrupt_vocative` | `side_talk_plain` | 0.74 |
| `interrupt_vocative` | `side_talk_vocative` | 0.77 |
| `interrupt_vocative` | `neutral` | 0.79 |

## As a gate: let the utterance through to the assistant when the score is above the threshold

| threshold | `interrupt` passed | `side_talk_plain` passed | Sep (points) | `neutral` passed |
|---|---|---|---|---|
| 0.02 | 98% | 83% | +14 | 70% |
| 0.04 | 91% | 52% | +40 | 40% |
| 0.06 | 84% | 29% | +55 | 19% |
| 0.08 | 75% | 12% | +63 | 9% |
| 0.10 | 67% | 6% | +61 | 2% |
| 0.12 | 62% | 2% | +60 | 2% |

The thresholds are read off the test events themselves; a held-out threshold would need the validation events.
