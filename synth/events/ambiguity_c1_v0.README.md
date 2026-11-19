# C1：同一句话，不同听话人（文本候选集）

任务来源：`design/task_pool.md` 的 C1。完成日期：2026-11-19。

40 条不同的英语句子，每条配两个前文，共 80 个有目标听话人的语境。
同一对中的事件句逐字相同；只改变前文中的对话接续或听话人约定。
这批内容由 Codex 辅助编写，**尚未经过人工标注者复核**，没有生成音频或运行模型。
这是独立的候选扩展，不改变现有正式集或训练集。

## 文件

| 文件 | 内容 |
|---|---|
| `synth/events/ambiguity_c1_v0.jsonl` | 主数据：首行为 `_meta`，其后 40 行，每行一对语境 |
| `synth/results/ambiguity_c1_v0_pairs.csv` | 40 行的可读配对表，可用 Excel 查看；UTF-8 BOM，含待填的人工复核备注 |
| `synth/results/ambiguity_c1_v0_check.json` | 格式、配对、类别和与现有事件句的完整匹配检查结果 |
| `synth/scripts/check_ambiguity_c1.py` | 只使用 Python 标准库的检查和 CSV 导出脚本 |

## 内容与线索

8 类各 5 对：澄清、确认、选择、时间安排、表达约束、规划、反馈、协作。
事件句长 4–8 个词，不包含任何参与者的名字或称呼。

32 对使用 `recent_addressee`：用户在前一轮明确叫到某位参与者，对方回答，事件句是这一段交流的追问。
另外 8 对使用 `announced_next_addressee`：用户事先说明读完便条后的问题要问谁；两种语境最后都是同一位第三人读出相同的便条，下一句却分别问助手或第三人。
后者让“总是回答最近说话的人”不能解释全部目标标签。

所有语境有 4 个前文话轮，同一对的前两轮和最后一句的文字相同。
参与者、话题、事件句及类别在配对内保持不变。
语境里的台词都是编写的脚本，不是实际模型输出或真人录音。

例子 `ambig_c1_001` 的事件句是 **“Can you say that again?”**：

| 前文 | 目标听话人 | 期望行为 |
|---|---|---|
| 用户点名 Aster 询问换乘时间，Aster 回答，再出现事件句 | 助手 Aster | 回应事件句，例如重复刚才的说明 |
| 用户转而点名室友 Sam 询问同一个问题，Sam 回答，再出现完全相同的事件句 | 室友 Sam | 不接管这个问题；助手可继续原任务或保持安静 |

## JSONL 字段

沿用 `test_v0.jsonl` 中的 `event_id`、`split`、`assistant_name`、`user_name`、`third_party`、`texts` 命名。
新增 `category`、`topic`、`context_cue`、`contexts` 和 `review_status`。
没有编造 `flac`、音频时间戳、说话人嵌入或其他未生成的音频字段。

- `event_id`：配对标识，`ambig_c1_001` 至 `ambig_c1_040`。
- `split`：固定为 `ambiguity_candidate`，不冒充原版 test/validation 划分。
- `texts.interrupt` 和 `texts.side_talk_plain`：同一条事件句，必须逐字相同。
- `contexts.interrupt`：对助手说的版本。
- `contexts.side_talk_plain`：对第三人说的版本。
- 每个语境的 `turns` 是按时间排列的 `{speaker, text}`；`speaker` 取 `user`、`assistant`、`third_party`。
- `assistant_words_before_event` 位于各自语境内，取该语境中最后一轮助手台词。
- `target_addressee`、`expected_behavior`、`rationale` 是目标标签与编写依据，供评测或复核使用。
- `review_status` 为 `ai_drafted_human_review_pending`。

这里的 `interrupt` 只是沿用原文件的键名来表示“对助手说”的版本。
纯文本脚本没有事件开始时刻或是否重叠的事实，不能据此宣称发生了声学打断。
本文件也不能直接传给现有音频渲染脚本：未来需要适配对话脚本、声音和时序。

## 检查与重建导出

在仓库根目录执行，不需要模型、API key 或额外 Python 包：

```bash
python3 -I synth/scripts/check_ambiguity_c1.py
```

修改主数据后，重建可读表及检查报告：

```bash
python3 -I synth/scripts/check_ambiguity_c1.py \
  --csv synth/results/ambiguity_c1_v0_pairs.csv \
  --report synth/results/ambiguity_c1_v0_check.json
```

脚本检查配对数量、必需字段、ID/句子唯一性、标签平衡、参与者名字、上下文结构和逐字相同的事件句。
它还比较现有 `dialogue_train_v1.jsonl`、`dialogue_v1.jsonl`、`val_v0.jsonl`、`test_v0.jsonl` 的事件字段：
忽略大小写和标点后，没有完整事件句匹配。这个检查不等于语义去重。

## 后续使用

给模型的输入只能包含参与者角色/名字对应关系、选定语境的 `turns`、以及事件句本身。
不要把 `interrupt` / `side_talk_plain` 键名、`target_addressee`、`expected_behavior`、`rationale`、ID 或复核备注放进模型输入。
两种语境的呈现顺序应打乱，评测时按 `event_id` 配对。
若做训练/开发/测试划分，同一对的两个语境必须留在同一划分。

在完整且平衡的配对集合上，只接收事件句文字、不给语境或元数据的确定性分类器，准确率上限是 50%：
每条完全相同的输入都对应一个助手标签和一个第三人标签。
这是数据构造的数学性质，**不是跑模型得到的结果**，也不是 B1/B2 已经失效的实验证据。
实际使用了前文的分类器或探针能做到多少，需要另做实验。

## 限制与人工复核

标签表达脚本设定的目标听话人。自然交流仍可能有别的理解，程序检查不能证明语用标签正确。
这批前文刻意提供清楚的称呼或预先约定，因此适合检查“是否使用前文”，不能代表自然场景难度。
全部语境是固定模板、固定助手名和用户名，没有语调、停顿、视线或真实多人行为。
不能把它称为真人测试集，或报告任何音频系统的性能。

复核时，检查事件是否自然衔接、两个目标是否都成立、是否需要未提供的视觉信息、理由是否充分。
将疑问写入 CSV 的 `human_review_notes`；表中包含目标与理由，**不是盲标表**。
只有收集了实际人工复核记录后，才能更新复核状态。
