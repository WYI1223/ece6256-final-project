# 人的基线：40 对同词句 × 三种上文（design/dialogue_test.md 37.2，任务池 P34）

- `addressee_human_v0.html`：单文件标注页，双击用浏览器打开；120 题，顺序固定打乱（种子 20261125，同一对的三种上文至少隔 12 题），页面里不含上文类别。做完点“保存结果”得到 `addressee_human_v0_<标注人>.csv`，放回本目录。
- `KEY_do_not_open_before_labeling.csv`：题号到句对、上文类别的对应。标完之前不要打开。
- 文本来自实际放给模型的句子（`gemini/runs/ambig_v0_live38/default/*/*/timeline.json` 的 turn1 / turn2 / reply / ev_amb）；助手自己的回答不在脚本里，页面上写成“（助手回答了）”。
- 这是读文字的判断；模型听的是合成语音。至少两人各做一遍。
