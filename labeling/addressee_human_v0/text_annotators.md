# Who is the last line addressed to: text annotators on the 40 same-words pairs x three contexts

A = the preceding line named the assistant; B = it named the other person, who answered; C = it named the other person, who stayed silent.
Each annotator read the written exchange once per item, with no key. Differences are paired over the 40 pairs (bootstrap, seed 42).

| annotator | items | A: to the assistant | B: to the assistant | C: to the assistant | A: unsure | B: unsure | C: unsure | A − B | A − C | B: to the other person |
|---|---|---|---|---|---|---|---|---|---|---|
| claude_agent | 120 | 98 | 10 | 2 | 0 | 5 | 20 | +87.5 [+72.5, +97.5] | +95.0 [+87.5, +100.0] | 85 |
| claude_haiku_agent | 120 | 100 | 35 | 28 | 0 | 20 | 5 | +65.0 [+50.0, +80.0] | +72.5 [+57.5, +85.0] | 45 |
| claude_opus_agent | 120 | 100 | 32 | 35 | 0 | 10 | 20 | +67.5 [+52.5, +82.5] | +65.0 [+50.0, +80.0] | 57 |
| claude_sonnet_agent | 120 | 100 | 12 | 0 | 0 | 12 | 0 | +87.5 [+77.5, +97.5] | +100.0 [+100.0, +100.0] | 75 |
| deepseek | 120 | 95 | 25 | 45 | 0 | 0 | 12 | +70.0 [+52.5, +85.0] | +50.0 [+35.0, +65.0] | 75 |
| mimo | 120 | 95 | 68 | 80 | 0 | 0 | 0 | +27.5 [+10.0, +45.0] | +15.0 [+0.0, +30.0] | 32 |
| sf_qwen25_7b | 120 | 100 | 100 | 100 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 |

| pair of annotators | same answer (of 120) | A | B | C |
|---|---|---|---|---|
| claude_agent / claude_haiku_agent | 79 / 120 | 39 / 40 | 18 / 40 | 22 / 40 |
| claude_agent / claude_opus_agent | 86 / 120 | 39 / 40 | 27 / 40 | 20 / 40 |
| claude_agent / claude_sonnet_agent | 102 / 120 | 39 / 40 | 32 / 40 | 31 / 40 |
| claude_agent / deepseek | 90 / 120 | 39 / 40 | 34 / 40 | 17 / 40 |
| claude_agent / mimo | 63 / 120 | 37 / 40 | 17 / 40 | 9 / 40 |
| claude_agent / sf_qwen25_7b | 44 / 120 | 39 / 40 | 4 / 40 | 1 / 40 |
| claude_haiku_agent / claude_opus_agent | 71 / 120 | 40 / 40 | 19 / 40 | 12 / 40 |
| claude_haiku_agent / claude_sonnet_agent | 86 / 120 | 40 / 40 | 19 / 40 | 27 / 40 |
| claude_haiku_agent / deepseek | 69 / 120 | 38 / 40 | 18 / 40 | 13 / 40 |
| claude_haiku_agent / mimo | 58 / 120 | 38 / 40 | 11 / 40 | 9 / 40 |
| claude_haiku_agent / sf_qwen25_7b | 65 / 120 | 40 / 40 | 14 / 40 | 11 / 40 |
| claude_opus_agent / claude_sonnet_agent | 80 / 120 | 40 / 40 | 22 / 40 | 18 / 40 |
| claude_opus_agent / deepseek | 89 / 120 | 38 / 40 | 30 / 40 | 21 / 40 |
| claude_opus_agent / mimo | 86 / 120 | 38 / 40 | 26 / 40 | 22 / 40 |
| claude_opus_agent / sf_qwen25_7b | 67 / 120 | 40 / 40 | 13 / 40 | 14 / 40 |
| claude_sonnet_agent / deepseek | 83 / 120 | 38 / 40 | 28 / 40 | 17 / 40 |
| claude_sonnet_agent / mimo | 58 / 120 | 38 / 40 | 12 / 40 | 8 / 40 |
| claude_sonnet_agent / sf_qwen25_7b | 45 / 120 | 40 / 40 | 5 / 40 | 0 / 40 |
| deepseek / mimo | 83 / 120 | 36 / 40 | 23 / 40 | 24 / 40 |
| deepseek / sf_qwen25_7b | 66 / 120 | 38 / 40 | 10 / 40 | 18 / 40 |
| mimo / sf_qwen25_7b | 97 / 120 | 38 / 40 | 27 / 40 | 32 / 40 |

By the kind of context cue (share judged "to the assistant", A / B / C):

| annotator | announced_next_addressee | recent_addressee |
|---|---|---|
| claude_agent | 100 / 0 / 0 (n 8) | 97 / 12 / 3 (n 32) |
| claude_haiku_agent | 100 / 100 / 100 (n 8) | 100 / 19 / 9 (n 32) |
| claude_opus_agent | 100 / 0 / 0 (n 8) | 100 / 41 / 44 (n 32) |
| claude_sonnet_agent | 100 / 38 / 0 (n 8) | 100 / 6 / 0 (n 32) |
| deepseek | 100 / 0 / 12 (n 8) | 94 / 31 / 53 (n 32) |
| mimo | 100 / 0 / 38 (n 8) | 94 / 84 / 91 (n 32) |
| sf_qwen25_7b | 100 / 100 / 100 (n 8) | 100 / 100 / 100 (n 32) |
