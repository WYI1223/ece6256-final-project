# Dialogue test: what the words of the event line alone can tell

Logistic regression on binary unigram + bigram features of the event line (numpy; L2; features seen in at least 2 training lines). Label: interruption = 1, side-talk = 0. Train: 300 training scripts (`dialogue_train_v1.jsonl`, written by DeepSeek); test: 60 test scripts (`dialogue_v1.jsonl`, written by hand). 95% intervals: bootstrap over scripts. "Without the shared opening": the words the three lines of a script share at the start are removed first.

## Full event line

| reading | training scripts, 5-fold by script (n = 300) | test scripts (n = 60) |
|---|---|---|
| AUC, int vs both side-talk lines | 0.98 [0.98, 0.99] | 0.96 [0.93, 0.98] |
| AUC, int vs unrelated side-talk | 0.99 [0.98, 0.99] | 0.96 [0.93, 0.99] |
| AUC, int vs related side-talk | 0.98 [0.97, 0.99] | 0.95 [0.91, 0.98] |
| within script: int above unrelated | 1.00 [0.99, 1.00] | 0.97 [0.92, 1.00] |
| within script: int above related | 0.97 [0.95, 0.99] | 0.97 [0.92, 1.00] |

## Without the shared opening

| reading | training scripts, 5-fold by script (n = 300) | test scripts (n = 60) |
|---|---|---|
| AUC, int vs both side-talk lines | 0.98 [0.98, 0.99] | 0.96 [0.93, 0.98] |
| AUC, int vs unrelated side-talk | 0.99 [0.98, 0.99] | 0.97 [0.94, 0.99] |
| AUC, int vs related side-talk | 0.98 [0.97, 0.98] | 0.95 [0.92, 0.98] |
| within script: int above unrelated | 1.00 [0.99, 1.00] | 0.93 [0.87, 0.98] |
| within script: int above related | 0.96 [0.94, 0.98] | 0.97 [0.92, 1.00] |

Strongest features of the full-line model (fit on all training scripts): towards interruption: `how`, `a`, `should`, `to`, `mention`, `too`, `and`, `should_i`, `you_mention`, `does`, `you_explain`, `explain`, `what`, `it`, `keep`; towards side-talk: `your`, `the`, `did`, `you_check`, `my`, `you`, `check`, `we`, `still`, `tonight`, `is`, `have`, `is_the`, `that_the`, `out`.
