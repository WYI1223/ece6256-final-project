# 文献库（2026-11-12 建）

为 milestone / 论文的 Background、Related Work、Limitations 和"澄清一次"扩展（见 `../design/clarify_once.md`）准备的带注释文献清单。BibTeX 在 `library.bib`；已经在 `../proposal/proposal.bib` 里的条目不重复收录，直接用原来的 key。

## 怎么读这份清单

**核对等级**（每条末尾）：

| 标记 | 含义 |
|---|---|
| ✓✓ | 两次独立抓取原始页面（arXiv / ACL Anthology / ISCA / Crossref / 会议页面），题目与作者一致 |
| ✓ | 抓取过一次原始页面，题目与作者一致 |
| P | 已在 `proposal.bib`，11/3 由团队按 arXiv 编号核对过 |
| ? | 只有搜索摘要，没抓到原始页面；引用前必须自己核对 |

**三条使用规则：**

1. 摘要里的数字可以信；凡是注明"正文表格"的数字，是从 arXiv HTML 表格里读出来的，写进论文前对一遍 PDF。
2. 2026 年的 arXiv 条目，录用会议以 arXiv comments 为准；清单里没写会议的就是页面上没有。
3. 本清单是一次检索的结果（四个主题、各约 80–90 次检索/抓取），"没查到"不等于"不存在"。

## 0. 对项目最要紧的八条

1. **"提问确认听话人"没查到先例。** 没有工作把澄清提问作为全双工/流式语音模型应对听话人不确定的动作，也没有人量过一次澄清对后续 side-talk 的影响。最近的三个邻居：FDB v1.5 把简短确认记作可接受的 `Uncertain` 标签，但五个系统的产出率只有 0–2%（`lin2025fdb15`）；Siegert 等让语音助手"承认听话人判断不确定"并据此持续学习，但那是唤醒词时代重训分类器（`siegert2021admitting`）；Rudovic 等证明上一轮上下文能改善后续的"是否对设备说"判断，但用的是独立分类器（`rudovic2024ddsd`）。
2. **风险：Moshi 可能不拿先前的内容来决定开不开口，但直接证据不多。** Instruct-FD 里 Moshi 对话轮指令的遵循率是 21.1%（正文 Table 3），PersonaPlex 47.0%，最好的 Gemini 64.4%，人 89.6%（指标不完全相同，只能粗比）（`tang2026instructfd`）。**这个数字的适用范围有限（11/12 重读正文）**：指令是以文本 system prompt 给的，不是用户在对话里说的；内容是话轮时机策略（backchannel / interrupt / listen / continue / acknowledge 五类）；每个场景只有约两个模型话轮；论文没有测"隔一段时间之后还记不记得"，也没有区分"没记住"和"记住了没照做"。所以它量的是对系统级时机指令的服从，不是"对话里先前说过的事实会不会影响后面的行为"，后者是我们要测的，没有查到现成的数字。更接近的一条是 Peng 等：全双工模型靠"被点名"和"沉默"这类表层触发开口，内容线索几乎不起作用（`peng2026floor`）。"拼接版"得到零结果仍是真实可能，设计里必须有对照让零结果也可报告。
3. **零结果时的退路在激活层，而且和老师实验室的工作接得上。** 不训练就能改话轮行为的现有办法是 activation steering（`chang2026inertia`、`chen2026styletransfer`）；Latent-IM（Heck 组）从语音 LLM 内部表示里恢复并引导"acknowledge / check / query / explain / reply"这些对话动作的选择（`avsian2026latentim`），其中 check / query 就是澄清类动作。
4. **Probe 这件事有先例，但没人 probe 过听话人。** Moshi 隐状态能预测话轮结束和 backchannel 时机（`riera2026sync`、`udupa2026turnmoshi`、`zufle2026backchannel`），MinMo / Freeze-Omni 的 L1 预测器本质上就是训练出来的 probe（`chen2025minmo`、`wang2024freezeomni`）。没查到任何对全双工或语音 LLM 隐状态做听话人 / talking-to-others 的 probe，也没查到 Moshi 的线性 probe（现有的是 LSTM、MLP、VAP 头）。
5. **语调对听话人判断的贡献不小，但人也远没到满分。** 机器侧：2012 年的结果是语调特征比词汇特征强（EER 12.6% 对 23.1%，`shriberg2012listen`），只用开头一两秒的说话风格就能分（`shriberg2013style`）。人侧：只看转写 46%（不高于随机），听音频 58%，音视频 63%（`lunsford2006addressee`）。所以"语调不稳定、不能单独解决"成立，"语调帮助很小"不成立；我们用 TTS 合成的测试集可能抹掉了这条线索，Limitations 要正面写。
6. **现在的语音 LLM 基本不用语调。** LISTEN、VoxParadox、StressTest 一致指向词汇主导；VoxParadox 还发现线索在编码器里还在、但 LLM 不用（`chen2026listen`、`pang2026voxparadox`、`yosha2025stresstest`）。这支持"信息在但没被用上"这个 probe 假设的合理性。
7. **有现成的真人录制测试集可以考虑。** HumDial-FDBench 有演员录制的 "speech directed to others" 子任务（dev 200 / test 200，训练集 0 条），Moshi 的拒识总分垫底（`wang2026humdial`）。Duplex-MPE 是多人全双工 benchmark，动作空间只有回答 / 沉默 / 停下，没有"提问"（`ma2026duplexmpe`）。能拿到数据的话，比我们自己录更省事。
8. **FDB v1.5 论文没有写 talking-to-others 用的是用户本人的声音。** 论文只写了远场处理（−8 dB、4 kHz 以上 −5 dB、两次反射），对打断和 backchannel 写了"same speaker voice"，对背景语音写了"different speaker voice"，对 talking-to-others 没写。我们"同声"的依据是自己的 ECAPA 测量（`pilot_R`），论文里要引自己的测量，不能说成 FDB 论文的说法。

## 1. 澄清提问、确认与 grounding

| key | 文献 | 要点 | 对我们的用处 | 核对 |
|---|---|---|---|---|
| `lin2025fdb15` | Lin et al., *Full-Duplex-Bench v1.5*, arXiv:2507.23159, ICASSP 2026 | 四种重叠场景；talking-to-others 的 judge 标签是 Respond / Resume / Uncertain / Unknown。正文表格：Moshi 0.20 / 0.19 / 0.02 / 0.59，GPT-4o Respond 0.91，Gemini Resume 0.99 | `Uncertain`（例："Could you repeat that?"）就是现成的"提问"类别，我们的 judge 表里已经有这一列 | P |
| `siegert2021admitting` | Siegert et al., *Admitting the addressee detection faultiness of voice assistants…*, Cognitive Systems Research 70, 2021 | 系统主动表达对听话人判断的不确定，并用持续学习适应个人的称呼习惯 | 概念上最近的先例；它是重训分类器，不是对话内的一问一答。具体怎么"表达不确定"要读全文 | ✓（仅书目，摘要来自搜索摘要） |
| `rudovic2024ddsd` | Rudovic et al., *Device-Directed Speech Detection for Follow-up Conversations Using LLMs*, arXiv:2411.00023 | 把上一句查询和 ASR 不确定性一起给 LLM，10% 误拒下误触发减少 20–40% | "先前上下文改善后续听话人判断"的直接证据，即我们的 carry-over 机制 | ✓✓ |
| `peng2026proactive` | Peng et al., *Proactive for Uncertainty: Cause-Aware Error Diagnosis and Interactive Clarification for Spoken Dialogue Systems*, arXiv:2605.25404, EMNLP 2026 Findings | 级联系统里按错误成因触发多轮澄清，WER 最多降 31% | "不确定就问"在语音里最近的工作，但不确定的是"说了什么"，不是"对谁说" | ✓ |
| `huang2026pardon` | Huang et al., *Pardon? Evaluating Conversational Repair in Large Audio-Language Models*, Findings of ACL 2026, pp. 19528–19541 | 可答 / 不可答配对的口语问题；EAR 分数是非补偿式的：该答时答、该问时问都要对 | 配对设计和非补偿式打分可以直接借用到"提问"的评测 | ✓✓ |
| `zhang2023clarify` | Zhang & Choi, *Clarify When Necessary*, arXiv:2311.09469 | 把澄清拆成三件事：什么时候问、问什么、怎么用答案 | 正好对应我们的三步：触发、问句、之后的行为 | ✓ |
| `shaikh2024grounding` | Shaikh et al., *Grounding Gaps in Language Model Generations*, NAACL 2024, arXiv:2311.09144 | LLM 的 grounding 行为比人少，偏好优化训练会让它更少 | 解释为什么模型不会自己问 | ✓ |
| `zhang2024clamber` | Zhang et al., *CLAMBER*, ACL 2024, arXiv:2405.12063 | 约 1.2 万条；LLM 识别歧义差，CoT / few-shot 会让它过度自信 | 文本侧的澄清 benchmark 引用 | ✓ |
| `gan2024clarqllm` | Gan et al., *ClarQ-LLM*, arXiv:2409.06097 | 任务型对话里的澄清与信息请求 benchmark | 同上 | ✓ |
| `clark1991grounding` | Clark & Brennan, *Grounding in communication*, 1991 | grounding 判据、最小协作努力、不同媒介的 grounding 代价 | "问一句"是有代价的 grounding 行为，所以只问一次 | ✓（仅书目） |
| `clark1989contributing` | Clark & Schaefer, *Contributing to Discourse*, Cognitive Science 13(2), 1989 | presentation / acceptance 两阶段 | 同上 | ✓ |
| `purver2001means` | Purver, Ginzburg & Healey, *On the Means for Clarification in Dialogue*, SIGdial 2001 | 澄清请求的形式与读法的语料研究 | 标准分类引用；"对谁说"的澄清在分类里几乎没有 | ✓ |
| `williams2007pomdp` | Williams & Young, *POMDPs for spoken dialog systems*, CSL 21(2), 2007 | 信念状态下的确认策略 | "置信度居中时确认"的决策论依据，接第 3 讲 | ✓（仅书目） |
| `young2013pomdp` | Young et al., *POMDP-Based Statistical Spoken Dialog Systems: A Review*, Proc. IEEE 101(5), 2013 | 综述 | 同上 | ✓（仅书目） |
| `bohus2005sorry` | Bohus & Rudnicky, *Sorry, I Didn't Catch That!*, SIGdial 2005 | 非理解错误与恢复策略的实证比较 | 恢复策略要实证比较的先例 | ✓ |

## 2. 听话人检测与"是否对设备说"

| key | 文献 | 要点 | 对我们的用处 | 核对 |
|---|---|---|---|---|
| `shriberg2012listen` | Shriberg, Stolcke, Hakkani-Tür & Heck, *Learning when to listen*, Interspeech 2012 | 人-人-机对话里判断是否对系统说。19% WER 下 EER：词汇 23.1%，语调 12.6%，合并 11.1% | 同一个人对系统和对旁人说话的经典设定，也是语调有用的最强证据；Heck 是作者之一 | ✓✓ |
| `shriberg2013style` | Shriberg, Stolcke & Ravuri, *Addressee detection … speaking style*, Interspeech 2013 | 只用节奏和发声力度，不用 ASR、不用说话人归一化，开头一两秒就够 | 说话风格这条线索是流式可用的 | ✓ |
| `mallidi2018ddud` | Mallidi et al., *Device-directed Utterance Detection*, Interspeech 2018, arXiv:1808.02504 | 声学 + 词汇 + 解码器特征融合，EER 5.2% | 标准 DDSD 基线：模型之外的独立分类器 | ✓ |
| `wagner2024multimodal` | Wagner et al., *A Multimodal Approach to Device-Directed Speech Detection with LLMs*, arXiv:2403.14438 | 无触发词；多模态相对纯文本 EER 降 39%，相对纯音频降 61% | 只靠文本或只靠音频都不够 | ✓ |
| `cohn2021alexa` | Cohn & Zellou, *Prosodic Differences in Human- and Alexa-Directed Speech…*, Frontiers in Communication 6, 2021 | 对 Alexa 说话更慢、基频更高、变化更大 | 语调差异真实存在，但依赖"对方是机器"的预设；模型越像人这条线索越弱（这句是我们的推断） | ✓ |
| `kim2026sas` | Kim et al., *Selective Attention System (SAS)*, arXiv:2604.08412 | 把"是否对设备说"做成基于交互历史的序列决策；音视频配置去掉交互历史，F1 从 0.95 掉到 0.57±0.03（纯音频配置 F1 0.86；11/24 按摘要更正，原先写成 0.86→0.57） | 历史上下文对听话人判断很重要 | ✓ |
| `fukuda2026meetings` | Fukuda et al., *Evaluating LLMs' Abilities for Addressee, Turn-change, and Next Speaker Prediction in Meetings*, Interspeech 2026, arXiv:2606.17542 | AMI 上比较监督模型、文本 LLM、多模态 LLM 和人；多模态 LLM 的听话人检测仍低于人 | 听话人检测对 LLM 仍未解决 | ✓✓ |
| `jovanovic2006addressee` | Jovanovic, op den Akker & Nijholt, *Addressee Identification in Face-to-Face Meetings*, EACL 2006 | 四人会议；话语 + 上下文 + 视线合起来最好 | 视线是主要贡献者，而语音模型没有 | ✓ |
| `inoue2025addressee` | Inoue et al., *An LLM Benchmark for Addressee Recognition in Multi-modal Multi-party Dialogue*, IWSDS 2025, arXiv:2501.16643 | 三方对话；约 20% 的话轮有显式听话人 | LLM 听话人识别 benchmark | ✓ |
| `mori2026address` | Mori et al., *On the Structure of Address in Multi-Party Dialogue: From Discrete Labels to Continuous Levels*, arXiv:2607.15648 | 主张"对谁说"是连续程度而非离散标签 | 支持存在一个"不确定"的中间带 | ✓ |
| `wang2026pitch` | Wang, Yu, Zhou, Chang, Siangliulue, Bragg, Jiang & Zhang, *When Should AI Chime In? Benchmarking Timely Contribution of Proactive Agents in Multi-Party Chat*（PITCH）, arXiv:2610.25896（2026-10） | 多人文字聊天里 AI 何时该发言：384 条候选发言、35 段对话、89 人的 1,091 个判断；15 个模型事后看全程选对时机 57.8%，实时逐轮决定 19.0%，普通人实时 23.7%；模型的理由 93% 是"相关"，几乎不考虑等待（数字来自摘要） | L22（11/19）引的；"相关不等于该开口"和我们相关旁白的结果同向；事后对实时的差距对应探针的整句对单帧。文字聊天，不是语音。引用前读正文 | ✓ |
| `chen2026hithink` | Chen, Yang, Wang, Gao, Zhang, Wang & Hu, *HiThink Turn: An Intent-Aware Turn-Taking Control Module for Full-Duplex Dialogue*, arXiv:2609.34096（2026-09） | 给级联式全双工系统用的流式话轮状态预测器（Qwen3-ASR-1.7B 上 LoRA），输入用户音频和系统播放状态，输出转写和状态（回应 / 附和 / 打断等），决定回应、继续播放还是打断。在 FDB v1 / v1.5 上评测；表 4 的非目标语音鲁棒性：Talk-to-Other 的续播率 0.870（Gemini Live 0.990，取自原论文）。没有说明旁白是否与用户同声；结论里说今后要加入对话上下文和说话人线索 | 第一轮评审（11/20）指出的最近邻：它是模型之外的独立模块，直接评了 FDB 的 talking-to-others。我们的区别在于诊断和改变一个正在生成语音的 Moshi 本身，并量改错一次决定的代价。原稿说"已发表的办法都按说话人身份门控"不对，要改 | ✓（子任务抓取 arXiv 摘要页和 HTML 全文，11/20；BibTeX 为手工构造） |

另有未收入 bib 的：SELMA（arXiv:2501.19377，✓）、Ouchi & Tsuboi 2016（EMNLP，✓）、op den Akker & op den Akker 2009（SIGDIAL，✓）、Wei et al. *Multi-Party Chat*（arXiv:2304.13835，✓）、Al-Ratrout et al. *Who Is Talking to the Agent?*（arXiv:2610.07732，✓）。

## 3. 多人语音交互的 benchmark 与系统

| key | 文献 | 要点 | 对我们的用处 | 核对 |
|---|---|---|---|---|
| `wang2026humdial` | Wang et al., HumDial 全双工赛道论文, arXiv:2604.21406 | 演员录制的双声道数据；拒识子场景含 third-party speech（120 / 200 / 600）和 speech directed to others（0 / 200 / 200）。拒识总分：Moshi 22.8 垫底（正文表格） | 真人录制的"转头对别人说"测试集，没有训练数据 | P |
| `ma2026duplexmpe` | Ma et al., *Duplex-MPE*, arXiv:2609.31948 | 2,000 个三到四人 + 一个助手的场景；显式 / 隐式点名成对。语音系统对两者的响应率没有显著差别，基于转写的 Gemini 3.1 Pro 差 64.3 点。动作空间没有"提问" | 最接近通话 / Discord 场景的 benchmark；可能的第二个测试平台 | ✓✓ |
| `shih2026mpbench` | Shih et al., *MP-Bench*, EMNLP 2026 Findings, arXiv:2609.13076 | 12 个语音 agent；实时 agent 的多人理解 ≤ 22%，多人话轮接近随机 | "现在该不该我说"在多人音频里接近随机 | ✓✓ |
| `xiong2026msibench` | Xiong et al., *MSI-Bench*, arXiv:2609.24812 | 过早响应率：Gemini 3.5 Flash 48.2%，GPT Realtime 2.1 28.1%，开源模型都 ≥ 66.1%（正文） | "没被点到就回答"被单独量出来 | P |
| `zhong2026iraf` | Zhong et al., *IRAF*, arXiv:2606.06559 | 用目标说话人嵌入预测帧级可靠度门控 | 身份门控的干净例子，对同声 side-talk 按构造无效 | P |
| `chen2025fireredchat` | Chen et al., *FireRedChat*, arXiv:2509.06502 | 个性化 VAD 只让主说话人打断 | 同上 | P |
| `liu2026lychee` | Liu et al., *Hierarchical Acoustic-Semantic Modeling…*（Lychee-FD）, ACL 2026, pp. 9264–9280 | Limitations 里点名 side-talk 是未解决的失败：任何插话都会停 | 顶会论文承认问题未解决，提的修法都是数据或模型改动 | ✓ |

另有：WearVox（arXiv:2601.02391，✓，含 side-talk 拒识任务）、MTR-DuplexBench（arXiv:2511.10262，Findings of ACL 2026，✓）、*Continue, Adapt, or Yield*（arXiv:2609.13117，✓）、HumDial 总览（arXiv:2601.05564，✓）。

## 4. 全双工模型、话轮预测、训练方法

**综述与模型**

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `lu2026survey` | Lu et al., 全双工综述, arXiv:2606.19453 | L0 模块级（外部调度）；L1 隐状态级（保留模块，但决策模块读 LLM 隐状态；MinMo 是主例，Freeze-Omni 在 L0/L1 边界）；L2 token 级（Moshi 等，取消显式决策模块）；L3 表示级（共享连续隐表示，"尚未实现"）。还指出 Fisher / Switchboard 没有第三方语音 | P |
| `chen2025survey` | Chen & Yu, *From Turn-Taking to Synchronous Dialogue*, arXiv:2509.14515 | 另一种分法：engineered vs learned synchronization | ✓ |
| `defossez2024moshi` | Moshi, arXiv:2410.00037 | 双流 + inner monologue | P |
| `roy2026personaplex` | PersonaPlex, arXiv:2602.06053 | 基于 Moshi，带文本角色提示和声音提示 | P |
| `nguyen2022dgslm` | Nguyen et al., *Generative Spoken Dialogue Language Modeling*, arXiv:2203.16502 | 2000 小时 Fisher 双声道，无文本双塔 | ✓ |
| `chen2025minmo` | MinMo, arXiv:2501.06282 | Full Duplex Predictor：单层 Transformer + softmax，约 1800 万参数，输入是 LLM 隐状态 | ✓ |
| `wang2024freezeomni` | Freeze-Omni, arXiv:2411.00774 | LLM 末层后加分类层，按 chunk 预测三种状态 | P |
| `yu2025salmonn` | SALMONN-omni, arXiv:2505.17060（只有 v1，页面没写会议） | 无编解码器的单一全双工语音 LLM，文字输出接流式合成器。按固定时长的时间块交错处理环境流和自己的输出；“显式思考”：LLM 在自己的输出序列里生成 `<think>`（听的时候每块一个，说完等切换时也是）和 `<shift>`（标记听→说、说→听两种切换），这些词元回填为输入（§3.3），显式比隐式好（§5.1）。打断数据：与当前对话相关的问题（应停）、无关问题（干扰项）、7 种附和词，含多说话人打断（§4.2）；测试的负例是第三人说的 50 个无关问题和 50 段静音（§4.3）。**第三阶段对打断和附和任务做 DPO**，同时保留部分 SFT 数据（§3.4）；SFT 后太容易被打断，DPO 前 10 步变得几乎不被打断，40 步后总 F1 0.86→0.90（表 6，batch 256；附录 D 表 9–11）。自称第一个把 RL 用于全双工语音 LLM（§2.2）。**没写偏好对怎么构造**（全文无 chosen / rejected） | ✓✓（11/23 读 arXiv HTML §2.2、3.3、3.4、4.2、4.3、5.1、5.3.2、附录 A、D） |
| `rafailov2023dpo` | Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023 (vol. 36, pp. 53728–53741), arXiv:2305.18290 | 用成对偏好直接训练策略，不另训奖励模型。损失是正文式 (7)：−E log σ(β log πθ(y_w\|x)/π_ref(y_w\|x) − β log πθ(y_l\|x)/π_ref(y_l\|x))；有 SFT 模型时 π_ref = π^SFT（§4）；默认 β = 0.1，TL;DR 摘要用 0.5（附录 B）。原文不含 SFT 项。注意作者顺序：会议版是 Manning 在 Ermon 前，arXiv 版相反，bib 按会议版 | ✓✓（11/23 读 arXiv HTML v3 §4、附录 B，NeurIPS 论文集页面和官方 BibTeX） |

**话轮预测与人类计时**

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `stivers2009universals` | Stivers et al., PNAS 106(26), 2009 | 十种语言都避免重叠、压缩沉默。注意：摘要说的是各语言均值落在跨语言均值 ±250 ms 内，"约 200 ms"这个数出自下一条 | ✓ |
| `levinson2015timing` | Levinson & Torreira, Frontiers in Psychology 6, 2015 | 话轮间隔约 200 ms，而产出潜伏期超过 600 ms，所以听者必须预测 | ✓ |
| `schlangen2011iu` | Schlangen & Skantze, *A General, Abstract Model of Incremental Dialogue Processing*, Dialogue & Discourse 2, 2011（会议版 EACL 2009） | 增量单元模型 | ✓ |
| `ekstedt2020turngpt` | TurnGPT, Findings of EMNLP 2020 | 文本侧的话轮预测 | ✓ |
| `ekstedt2022vap` | Voice Activity Projection, arXiv:2205.09812 | 自监督预测双方未来的语音活动 | ✓ |
| `skantze2025hri` | Skantze & Irfan, *Applying General Turn-taking Models to Conversational HRI*, HRI 2025, arXiv:2501.08946 | Furhat 机器人上 TurnGPT + VAP 对比沉默阈值，39 人被试内实验，延迟和打断都显著减少 | ✓ |
| `ekstedt2022prosody` | Ekstedt & Skantze, *How Much Does Prosody Help Turn-taking?*, SIGDIAL 2022 | 扰动输入音频去掉特定语调信息，VAP 确实在用语调 | ✓ |
| `russell2026prosodic` | Russell, Charuau & Harte, ICASSP 2026, arXiv:2601.13835 | 只留语调（听不清词）的输入预测话轮和干净语音差不多 | ✓ |

**训练全双工行为**

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `ohashi2026alignment` | Ohashi, Zeghidour, Défossez, Kharitonov, *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, arXiv:2606.11167, EMNLP 2026 Main（arXiv comments） | GRPO，每个行为轴一个奖励（停顿、话轮、backchannel、用户打断）加 LLM 质量奖励；训练片段从人类对话语料里截；Moshi 和 PersonaPlex。四个行为里没有 side-talk。在 Fisher 上做 RL 降低了 PersonaPlex 的 Safety 分。§2.2 把 SALMONN-omni（DPO）和 ORISE（REINFORCE）列为优化对话动态的先例。**11/27 补：摘要脚注 1 写明发布的检查点就是 `kyutai/moshika-rl-seamless` 和 `kyutai/personaplex-rl-seamless`**；方法是 GRPO，目标只在文字词元上算，奖励在解码后的语音上算（§3.2），训练片段取自 Fisher 和 Seamless Interaction（§4.1）。Hugging Face 元数据：底座 `kyutai/moshika-pytorch-bf16`，数据集 `facebook/seamless-interaction`，CC BY-NC 4.0，2026-06-02 建库 | ✓（11/23 读摘要和 §2.2；11/27 读摘要脚注、§1、§3.2、§4.1 的相关句，查了 HF 元数据） |
| `kim2026duplexgen` | Kim et al., *DuplexGen*, EMNLP 2026, arXiv:2607.26178 | 课上说的那篇。用 slot 级人类偏好标注校准 LLM 的话轮预测，再合成场景自适应对话；只用 Switchboard 的预测器和人类偏好对不上 | ✓✓ |
| `li2026duplexpo` | Li et al., *Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning*（DuplexPO）, arXiv:2607.07148（页面没写会议） | 把“何时说”和“说什么”分开。从 Fisher / Seamless 人类对话里，在每个智能体说话段前后截“动态关键窗口”（前留 L、后留 B）；**窗口之前的历史 teacher forcing，只在窗口内采样续写**（§3.2–3.3），用按事件分解的规则奖励 FCDR（起始时机、backchannel、被打断时让出、参与度正则，§3.4）打分，GRPO 优化，KL 约束（§3.5）。模型：Nemotron-VoiceChat 配方、Qwen2.5-7B 骨干，12.5 Hz（附录 B）。附录 J：同一窗口内最高/最低奖励的续写组成 DPO 对，GRPO 在多数指标上更好。正文：加 Fisher / Seamless 对话做 SFT 会让所有动态指标退步 | ✓✓（11/23 读 arXiv HTML §2.2、3.1–3.5、4.1–4.2、附录 B、J） |
| `hsiao2026aspirin` | Hsiao et al., *ASPIRin*, arXiv:2604.10065 | 把词表投影成说 / 不说的二元状态再做 GRPO，规则奖励平衡打断用户和响应延迟；直接在原始词元上做 RL 会让语义崩、重复，投影后重复 n-gram 降一半以上 | ✓（11/23 读摘要） |
| `arora2026rlaif` | Arora et al., *Optimizing Conversational Quality in Spoken Dialogue Systems with RLAIF*, arXiv:2601.19063（页面没写会议） | 多奖励 DPO（语义、音质 / 可懂度、情绪一致），偏好对来自 Switchboard 语境下采样的 10 个候选（§6.1）；对 blockwise 双工模型 SCoT 把逐块对数概率加总进 DPO（§4.2，式 4），双工上 ROUGE-L 19.8→23.1（§7.4）。优化的是回答内容质量，不是话轮时机；单奖励只改善自己那个指标 | ✓✓（11/23 读 arXiv HTML §4.1–4.2、6.1、6.3、7.4） |
| `arora2025talkingturns` | Arora et al., *Talking Turns*, ICLR 2025, arXiv:2503.01174 | 系统接话时机不对、打断太急、很少 backchannel | ✓ |
| `wu2025aligning` | Wu, Mazaré, Zeghidour, Défossez, *Aligning Spoken Dialogue Models from User Interactions*, ICML 2025（PMLR 267:67476–67498）, arXiv:2506.21463 | **在 Moshi 上做离线偏好优化**。数据：部署 Moshi 收集的真实对话，LLM 评审标出问题回复，构造 15 万+ 偏好对；语境截到问题回复之前的用户最后一句，胜/负是同一语境下的不同续写（§4.2）。时机类问题里，负例是模型打断用户或**长时间沉默不答**，正例是推迟到用户说完、或按时给出回答（§4.2）。只用**文本流**的概率算 DPO，文本 + 音频一起算训练不稳（§4.1，式 3–4）；用长度归一的 DPO-LN，β = 0.3（附录 A、B）。表 2：只用“该答不答”对（Type-C）QA 涨但语速失控（replay length 20.8→88.5），加上“打断用户”对（Type-B）能压住；最终混合下采样了不答对。用户语音按原时间戳用 TTS 重合成（隐私）。**11/24 补：时机类的负例就是部署中的 Moshi 真实产生的打断或沉默，正例才是构造的**（推迟到用户说完后，或由 Mistral Large 2 补写、TTS 合成，§4.2）；数据是离线收集、离线训练的。§6.1 表 4：换一个声音略有不同的模型（作者称之为 off-policy）用同一批数据训练，QA +1.0，replay length 19.3→91.3；§7 把在线 RLHF 列为未来工作 | ✓✓（11/23 读 arXiv HTML 摘要、§4.1–4.2、5.1–5.3、6.1.1–6.1.3、7、附录 A–B；PMLR 目录页） |

**偏好优化里加监督项、在线蒸馏、DAgger（11/23 协调会话要的出处）**

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `pang2024irpo` | Pang et al., *Iterative Reasoning Preference Optimization*, NeurIPS 2024（vol. 37, pp. 116617–116637）, arXiv:2404.19733 | DPO + NLL：L = L_DPO + α·L_NLL(胜者)，NLL 按回复长度归一，参考模型取上一轮模型（§2 式 1）；摘要称 NLL 项“crucial” | ✓✓（11/23 读 arXiv HTML §1–2；NeurIPS 官方 BibTeX） |
| `liu2024sftregularizer` | Liu et al., *Provably Mitigating Overoptimization in RLHF: Your SFT Loss is Implicitly an Adversarial Regularizer*, NeurIPS 2024（vol. 37, pp. 138663–138697）, arXiv:2405.16436 | 理论上推出“偏好优化损失 + 监督模仿损失”的目标（RPO），说明 SFT 项是缓解过优化的正则 | ✓（11/23 读摘要和引言；NeurIPS 官方 BibTeX） |
| `agarwal2024gkd` | Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*（GKD）, ICLR 2024（arXiv comments）, arXiv:2306.13649 | 学生在自己生成的序列上接受老师的逐词反馈，缓解训练与推理分布不一致；可换散度，可和 RLHF 结合 | ✓（11/23 读摘要） |
| `gu2024minillm` | Gu et al., *MiniLLM: On-Policy Distillation of Large Language Models*, ICLR 2024（arXiv comments）, arXiv:2306.08543 | 反向 KL + 在线策略优化的蒸馏 | ✓（11/23 读摘要） |
| `ross2011dagger` | Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS 2011, PMLR 15:627–635, arXiv:1011.0686 | 模仿学习里后续观测取决于自己先前的动作；迭代地在自己诱导的状态分布上收集专家标注、训练平稳确定策略 | ✓（11/23 读 PMLR 页面和 arXiv 摘要；“DAgger”这个名字在正文里，PDF 没打开） |

只看到引用、没读原文的：ORISE（Chen et al. 2025，在线 REINFORCE 处理打断和附和，Ohashi §2.2 和 DuplexPO §2.2 都引了）、Align-SLM（Lin et al.，ACL 2025，arXiv:2411.01834，无文本口语 LM 的 RLAIF/DPO）、SpeechAlign、ParaS2S、WavAlign。

另有：SteerDuplex（NeurIPS 2026 workshop，✓，报告了 reward hacking；11/24 读了正文，条目见下表 `tyagi2026steerduplex`）、SteerablePlex（arXiv:2610.12201，✓）、Dual-Axis Generative Reward Model（arXiv:2604.14920，✓）、ORISE（?，没找到原始页面；11/24 再查：HumDial 窗口似然文和 CharDuplex 都把它引成 Chen et al. 2025，*Reinforcement Learning Enhanced Full-Duplex Spoken Dialogue Language Models for Conversational Interactions*，COLM 2025，都没给 arXiv 号，原文仍没找到）。

**GRPO / RLVR 的出处，和全双工时机上的在线 RL（11/24 协调会话要的）**

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `shao2024deepseekmath` | Shao et al., *DeepSeekMath*, arXiv:2402.03300（v3，无会议） | **GRPO 原始出处**（§4.1）。式 3：对每个问题从旧策略采 G 个输出，PPO 式的逐词裁剪比值 × 优势，**KL 不放进奖励而是直接加在损失里**（式 4，无偏估计 πref/πθ − log(πref/πθ) − 1）。结果监督：优势 = (r_i − mean)/std，组内归一，整条输出每个词同一值（§4.1.2）；另有过程监督（§4.1.3）。不需要价值模型（图 4）。**原文的奖励是训练出来的奖励模型**（§4.2：KL 系数 0.04，每题采 64 个，策略每次探索后只更新一次）。§5.2.1 统一框架表把 DPO/RFT 归为离线采样、Online RFT/GRPO 归为在线；图 5：Online RFT 后期明显优于离线 RFT | ✓✓（11/24 读 arXiv HTML v3 §4.1–4.2、5.2.1–5.2.2） |
| `guo2025deepseekr1` | Guo et al., *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*, Nature 645:633–638 (2025), arXiv:2501.12948 | 用 GRPO（引 Shao 2024）+ **规则奖励**（准确性：答案匹配 / 编译跑测试；格式：`<think>` 标签）训练 R1-Zero（§1、§2.2）。"GRPO + 规则可验证奖励"最常引的就是这篇 | ✓（11/24 读 arXiv HTML v2 §1、§2.2，Nature 页面核对标题卷页） |
| `lambert2024tulu3` | Lambert et al., *Tülu 3*, arXiv:2411.15124（v5；abs 页没写会议） | **"RLVR"这个名字的出处**：摘要称其为"a novel method we call"RLVR。§6 式 7–8：RLHF 目标里把奖励模型换成验证函数 v(x,y)=α（对）/0（错），减 β·KL；α=10；**优化器是 PPO，不是 GRPO**；数据是 GSM8K、MATH、IFEval 式约束（表 22）。自述是 STaR 等自举推理方法的简化形式 | ✓✓（11/24 读 abs 页和 HTML v5 §6、6.1） |
| `hu2026windowlikelihood` | Hu et al., *Integrate the Reward, Don't Sample It: Window Likelihood for Interruptions and Backchannels in Full-Duplex Speech Models*, arXiv:2610.35581（v4；HTML 标题略不同：…for Telling Interruptions from Backchannels…；无会议） | **和我们最接近的一篇**。打断 / 附和二分类，规则窗口奖励（2 s 窗口内停没停，式 2），明确"no LLM judge"。WL：从当前策略采一条续写，teacher-forced 算每帧停止概率 p_k，窗口停止概率 S=1−∏(1−p_k)（式 3）；打断 −log S、附和 −log(1−S)，加 β=0.05 的 KL（式 5–7），续写本身不回传梯度。§4.2：GRPO 在 S→0 时梯度消失，log 形式不会。对 GRPO G16 和两种掩码：Lychee-FD F1 91.4 vs 最好 GRPO 84.2，MiniCPM-o 89.6 vs 83.9；BayLing、Freeze-Omni 上 GRPO 塌掉（表 2，§6.1）。Kyutai 的 GRPO 检查点 PersonaPlex 52.4 < 基座 61.7。**不讨论 DPO** | ✓（11/24 子代理读 HTML v4 §1–7 原文，附录只有摘要；我没有亲自读） |
| `jung2026hiplex` | Jung et al., *HiPLEX*, arXiv:2610.07727（无会议） | Moshi / PersonaPlex 上的 GRPO，把"控制"和"内容"分开算优势（§3.3）。时机奖励全是规则（Silero VAD：起说延迟、抢说惩罚、停顿闯入、附和、被打断让出），语义奖励用 LLM 评审（附录 H）。在 Seamless 录音窗口上做当前策略的 rollout，一组共享同一用户语境（§3.3）。只用时机奖励会让语义质量下降、重复增多（§1，附录 M） | ✓（11/24 子代理读 HTML 前段原文，中段只有摘要） |
| `wu2026charduplex` | Wu et al., *CharDuplex*, arXiv:2609.34461（无会议） | GLM-4-Voice 上 GRPO；奖励 = 两个 LLM 评审（角色一致、交互质量）+ 两个确定性时机项（按时开口、被打断后让出，缺失记 −1，式 4–5）。**在 LLM 模拟用户的实时对话里 rollout**（FDGym），并明说预录续写做不到这一点（§3.4） | ✓（同上） |
| `tyagi2026steerduplex` | Tyagi et al., *SteerDuplex*, arXiv:2609.12623（abs 页无会议；先前记录为 NeurIPS 2026 workshop） | Moshi 上两阶段 RL（GDPO），规则时机奖励 + 波形完整性门 + LLM 评审。§7.2：只奖励"快"会出现空回复；"一直安静的模型也能拿到打断分"——reward hacking 的直接例子 | ✓（同上） |

**DPO 负样本在当前策略下本来就不太可能出现时会怎样（11/24）**

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `ren2025learningdynamics` | Ren & Sutherland, *Learning Dynamics of LLM Finetuning*, ICLR 2025（官方论文集页）, arXiv:2407.10490 | **"squeezing effect"**：对一个回复施加负梯度，会压低几乎所有输出的概率，并把这部分概率挤到模型原本最自信的输出上；**负梯度加在本来就不太可能的输出上时最严重**（§1；§3.3；图 2 的"valley"）。§3.3：离线 DPO 的 y⁻ 不是从模型采的，很可能落在低谷，于是几乎所有回复的置信度都被压低。§3.2：由此解释为什么负梯度大的算法需要在线采样。§4.2/图 4：margin 一直涨，chosen 的置信度涨得不多；teacher-forced 的 greedy 序列置信度涨得很快，作者说这会强化模型原有的偏好 | ✓✓（11/24 亲自读 arXiv HTML v4 §1、§3.2–3.3、§5；ICLR 论文集页）；§4.2 细节和附录 D–E 来自子代理 |
| `tajwar2024preference` | Tajwar et al., *Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data*, ICML 2024, arXiv:2404.14367 | 在线采样和"负梯度"（压低坏回复）都比离线最大似然好，两者互补；**高奖励回复落在参考策略低概率区时**两者尤其重要（摘要，§1，图 1）。说的是参考策略下高奖励区的位置，**不是**"被拒样本在当前策略下概率低" | ✓（子代理读 HTML v3 §1–5.2.2） |
| `razin2025likelihood` | Razin et al., *Unintentional Unalignment: Likelihood Displacement in DPO*, ICLR 2025, arXiv:2410.08847 | 损失在降、chosen 的对数概率也在降（likelihood displacement，定义 1）；用隐藏表示的 CHES 分预测，**取决于 chosen 和 rejected 有多像**，不是 rejected 的概率（§4，Takeaway 2）。和我们"共享前缀、只在决定点分叉"的配对有关：两条续写很像 | ✓（子代理读 HTML v4 §1–5、附录 D） |

**结论（11/24）**：没找到哪篇明说"DPO 的 margin 越拉越大、但自由生成的行为不变"。机制上最接近的是 Ren & Sutherland 的 squeezing effect：负梯度打在模型本来就不太可能的续写上，被挤走的概率会流向模型原有的众数输出。在我们的设定里，这个众数就是基座原本的行为。用"可能解释"的语气引，不要写成他们证明了我们的现象。

**在线 RL 这七篇管不管旁人说话 / side-talk（11/24，全文关键词检索 side-talk、third-party、addressee、device-directed、bystander、background speech、other speaker、multi-party 等，命中处读上下文）**：**没有一篇把"不是对助手说的话"作为训练目标或奖励项。**
- `ohashi2026alignment`：训练的四个轴里没有这一项。只在附录 C 表 4 的 MTR-DuplexBench "Background Speech"（能否忽略非用户说话人）上做了评测，RL 后成功率反而略降：Moshi 44.8 → RL(Fisher) 41.8 / RL(Seamless) 41.1。
- `tyagi2026steerduplex`：RL 窗口里有 "noise" 和 "speech-mirror" 两类场景（§3.2），但正文没定义，看不出是否包含旁人说话。只在 FDB-v1.5 上评测（§6.2，表 11）：background speech 60% → 59%，"speech directed elsewhere" 后恢复 42% → 48%。
- `hsiao2026aspirin`：只在引言里把 background speech、addressee detection 列为全双工要面对的问题，方法和奖励不涉及。
- `li2026duplexpo`、`jung2026hiplex`、`wu2026charduplex`、`hu2026windowlikelihood`：没有相关内容。DuplexPO 只在 SFT 数据里混了非语音噪声（Freesound / MUSAN）。

**"Counterfactual training"在文献里指什么（11/24，用户提的方向；协调会话要的出处）**

文献里没有一个统一定义的 "counterfactual training"。下面按用法分组。"读原文"指我在 arXiv HTML 上读了相应章节；"摘要"指只读了 abs / 出版社页面。

| 用法 | key | 文献 | 实际做什么 | 核对 |
|---|---|---|---|---|
| (a) 反事实增强 / 最小改动对 | `kaushik2020cad` | Kaushik, Hovy & Lipton, ICLR 2020（arXiv comments）, arXiv:1909.12434 | 人工把每条文本改成反事实标签：改动尽量小，保持通顺。只用原始数据或只用改写数据训练的分类器都依赖伪特征，两者合起来训练则不敏感 | 摘要 |
| (a) | `teney2020counterfactual` | Teney, Abbasnedjad & van den Hengel, ECCV 2020（ECVA 页面） | 用现有数据里"几乎相同、标签不同"的成对样本加一个辅助目标，**让决策函数的梯度方向和这对样本之间的输入差一致**（gradient supervision）；分布外测试集上更好。最贴近"同一句、标签相反的成对样本"的训练式用法 | 摘要（ECVA 页面 + arXiv abs） |
| (a) 只评测不训练 | `gardner2020contrast` | Gardner et al., *Contrast Sets*, Findings of EMNLP 2020, pp. 1307–1323 | 测试集上做小而有意义、通常翻转标签的改动，测局部决策边界；模型分数最多掉 25% | 摘要（ACL Anthology） |
| (a) 视觉问答 | `chen2020css` | Chen et al., *Counterfactual Samples Synthesizing*（CSS）, CVPR 2020, arXiv:2003.06576 | 遮住关键物体或关键词并改标签，生成反事实训练样本，原样本和生成样本一起训。原文称之为 "training scheme" | 摘要 |
| (b) 标题就叫 Counterfactual Training | `altmeyer2026counterfactualtraining` | Altmeyer et al., SaTML 2026（arXiv comments 写已接收）, arXiv:2601.16205 | **和我们的问题无关**：可解释性 / 算法追索。训练时用梯度下降在线生成反事实解释，让学到的表示和"可信、可执行"的反事实一致（§3.1，定义 3.1）；对象是分类器，顺带提高对抗鲁棒性 | 读原文（§3.1） |
| (c) 因果推断：推断时减掉捷径分支 | `niu2021cfvqa` | Niu et al., *Counterfactual VQA*, CVPR 2021, arXiv:2006.04315 | 把语言偏置看作"问题→答案"的直接效应，从总效应里减掉；用的是推断框架，不靠数据增强 | 摘要 |
| (c) 全双工上的同类做法（推断时、无训练） | `nishi2026spurious` | Nishi, *Causal Analysis and Mitigation of Spurious Onsets in Full-Duplex Speech LLMs*, arXiv:2609.13445 | Moshi / PersonaPlex 每个拟开口的帧都和一个"把刚到的用户音频换成静音"的反事实续写比较下一词分布，差异小于阈值就压掉开口（图 1）。不重新训练 | 读原文（摘要、图 1） |

**反事实对直接当偏好对（DPO 类）**

| key | 文献 | 做法 | 核对 |
|---|---|---|---|
| `wang2026gplan` | Wang et al., *GPlan*, RecSys '26, pp. 1119–1127, arXiv:2605.28888 | **和我们最像。** 两个只差时空变量的上下文 x / x′ 各配一个合适的计划，**双向成对**：x 下 x 的计划为胜、x′ 的计划为负，x′ 下反过来（§4.2.1）。原文说对称是关键，因为负例"只是对当前上下文不对"。§4.2.2 明说**普通 DPO 会把 π(y⁻\|x) 一直压低，可 y⁻ 在自己的上下文里是有效的**，会损伤 SFT 学到的能力；于是加 anchor（式 9，π(y⁺) 不许低于参考）、margin 上下界（式 10–11）、两者平均漂移居中（式 12）。表 4：同一批反事实对，普通 DPO 让 Acc@1 从 62.6 降到 62.1，SC-DPO 62.7 | ✓✓（读原文 §4.2.1–4.2.2、表 4） |
| `sun2026scope` | Sun et al., *SCOPE*, arXiv:2608.06377 | 每道题四种匹配条件（干净 / 误导 / 正确上下文 / 无关上下文），DPO 对在四种条件间均衡；只用"误导"对的 DPO 会让模型干脆忽略所有上下文，看着鲁棒、其实没用（摘要，贡献 2） | ✓（读摘要和引言贡献列表） |
| `bi2025contextdpo` | Bi et al., *Context-DPO*, Findings of ACL 2025, pp. 10280–10300 | 给一个反事实上下文：忠实于上下文的回答为胜，坚持事实知识的回答为负。**同一上下文下的两条回答，不是交换上下文** | ✓（读摘要、引言） |
| `butcher2024counterfactualdpo` | Butcher, arXiv:2401.09566 | 用带风格指令的提示（treatment）和对照提示（control）生成两条回答，treatment 的为胜，**训练时假装两条都由 control 提示生成**（图 1）。即"换掉条件、保留回答"，用来去掉对指令的依赖 | ✓（读摘要、图 1 说明） |

**用在听话人判断 / 全双工"旁人说话"上的**：没找到用反事实对**训练**的工作。最接近的几篇：
- `li2026speakerturn`（SpeakerTurn，arXiv:2610.39828）：以目标说话人的注册录音为条件，因此"同一段干预，换了目标说话人参考就要做相反的决定"（§II-B）；但只用这种**换参考的对**做了 10 对评测（全对），训练是普通交叉熵。只读了摘要、§II、§IV。
- `ma2026duplexmpe`：同一请求做显式 / 隐式点名两种版本，成对评测。
- `peng2026floor`：同一主题下只换触发句的匹配刺激，其中 Rhetorical 一类是"问句形式但不是对模型说的"。只评测。
- `akhtiamov2020complexity`（Sensors 20(9):2740, 2020）：用"复杂度相同"的对人 / 对机通话控制混淆因素（摘要）；训练用的是数据增强，不是反事实对。
- `kim2026sas`：去掉交互历史，F1 大幅下降。说明听话人判断依赖上下文，但没有成对训练。

**用户说的 "counterfactual training" 实际指：知道自己做不到、如实说做不到（11/24 第三轮）**

文献里这件事没有叫 "counterfactual training" 的。常见名称：self-knowledge / knowing what they don't know（知识边界）、contextual noncompliance / unsupported requests（能力边界，含"没有的模态"）、tool hallucination / limit-awareness（工具或能力缺失时编造动作）。

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `brahman2024coconot` | Brahman, Kumar et al., *The Art of Saying No: Contextual Noncompliance in Language Models*（CoCoNot）, NeurIPS 2024 Datasets & Benchmarks（arXiv comments）, arXiv:2407.12043 | **最该引。** 不服从分类法里有 "Unsupported requests"，第一类就是 **modality limitations**：要求处理或生成模型没被设计 / 训练处理的模态（音频、视频、图像等，§2）。期望的回答是"说明该模态不受支持"（附录表 4）。表 2：不加系统提示时 Unsupported 类的服从率 GPT-4 11.5%、GPT-4o 19.1%、Llama-3-70b 29.9%。**有 contrast set**：同主题但应当照做的请求（附录 A.2，102 条人工检查 93 条有效），用来测过度拒绝；训练上，直接 SFT 会过度拒绝、伤通用能力，LoRA 更平衡，再用 contrast set 做 DPO 压过度拒绝（§4，表 3） | ✓✓（读 arXiv HTML v2 摘要、§2、§4、附录 A.2、表 2–3） |
| `ross2025when2call` | Ross et al., *When2Call: When (not) to Call Tools*, NAACL 2025, pp. 3391–3409 | 四选一：调用工具 / 追问 / **说做不到** / 直接答（=幻觉）。**成组构造**：每个原题生成三个版本，原题（应调用工具）、改成需要追问的、改成用现有工具做不到的（§2.2），所以"同一工具环境、请求略改、正确行为相反"。训练：RPO 偏好对，正确选项为胜、随机一个错误选项为负，并另加工具调用的对防止退化（§3.3.2）。SFT 让 4B 模型在 BFCL Live AST 上掉 6.2%、"有点太保守"，RPO 掉得少（§3.4） | ✓✓（读 arXiv HTML 摘要、§1、§2.2、§3.3.2、§3.4；Anthology 页核对页码） |
| `kirmayr2026carbench` | Kirmayr, Stappen & André, *CAR-bench*, arXiv:2601.22027 | **车载语音助手场景**（文本 agent + LLM 模拟用户）。Hallucination 任务：从 Base 任务里**删掉需要的工具、参数或工具结果**，请求变得不可满足，要求模型明确承认能力缺失、不编造（§3.2，90 个）。这就是"同一请求，有没有工具，正确行为相反"的评测版。摘要：前沿模型在这类任务上常违反政策或编造信息 | ✓（读摘要、§1、§3.2–3.3） |
| `zhang2024toolbh` | Zhang et al., *ToolBeHonest*, arXiv:2406.20015 | 工具增强 LLM 的幻觉诊断：可解性判断、规划、缺失工具分析；三种情形：缺必要工具、只有"可能的"工具、工具功能受限。Gemini-1.5-Pro 45.3 / GPT-4o 37.0（满分 100）；主要错误在判断任务是否可解 | 摘要 |
| `lee2026pch` | Lee, *Protective Capacity Hallucination*, arXiv:2607.13596 | 模型在"保护者"角色下声称做了做不到的现实动作（如联系急救）；判据之一是 "I'll / I'm going to + 物理动作动词"。摘要：多方对话式输入把这种现象推到接近满格。**和用户举的 "Sure, I'll check" 是同一类错误**，但只测文本 LLM | 摘要 |
| `zhang2024rtuning` | Zhang et al., *R-Tuning*, NAACL 2024（arXiv comments） | refusal-aware 指令微调：对超出参数知识的问题教模型说 "I don't know"；拒答能力能迁移到别的任务 | 摘要 |
| `yin2023selfaware` | Yin et al., *Do LLMs Know What They Don't Know?*（SelfAware）, Findings of ACL 2023（arXiv comments） | "self-knowledge" 的常用出处；数据集含不可回答问题和**对应的可回答版本** | 摘要 |
| `kadavath2022know` | Kadavath et al., *Language Models (Mostly) Know What They Know*, arXiv:2207.05221 | P(True)、P(IK)：模型能在一定程度上预测自己会不会答对 | 摘要 |
| `wang2024mmsap` | Wang et al., *MM-SAP*, arXiv:2401.07529 | 多模态模型"知道自己能看到 / 看不到什么"（self-awareness in perception） | 摘要 |

**语音 / 全双工上**：没找到测或训"没有的模态 / 做不到的物理动作就如实说"的工作。相关的只有：
- `lin2026fdb3`（FDB-v3，读 HTML 附录的评分提示）：工具都给了，评审提示把"说自己做不到 / 没有工具 / 拒绝"判为错。说明现有语音 benchmark 只惩罚拒绝，不测"该拒绝"。
- `kirmayr2026carbench`：场景是车载语音助手，但模型是文本 agent。
- 库里已有的 FDB v1 / v1.5 / v2、HumDial、Duplex-MPE 没有"能力边界"类别（按各自条目里记的类别；没有为此重新逐篇读）。

**"先等一会儿看有没有别人接话，没人接再开口"**：有直接先例。
| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `bohus2011multiparty` | Bohus & Horvitz, *Multiparty Turn Taking in Situated Dialog: Study, Lessons, and Directions*, SIGDIAL 2011, pp. 98–109 | **§4.2 的规则**：系统在两种情况下接话，(1) 话轮交给了它，(2) **有人把话轮交给了别人，但在预设时长内没人接**；多数情况等 3.5 s，被打断后重新拿话轮时等 500 ms，连续冲突再加长。§5.2、表 1：判定"不是交给我"时系统等待（null），**评审认为等待总体有代价**，取决于最后有没有人接；没人接时系统延迟接话（Delayed System Take）。277 次把"交给我"漏判，系统显得没反应，用户只好重复。作者主张用决策论在等待中持续重估 | ✓✓（读 PDF 全文 §4.2、§5.2；PDF 由 web-fetch 下载、本地 pdftotext 转换） |
| `johansson2015opportunities` | Johansson & Skantze, *Opportunities and Obligations to Take Turns in Collaborative Multi-Party HRI*, SIGDIAL 2015, pp. 305–314 | Furhat 机器人 + 两个用户。把话轮和听话人判断合成一个分级决策："Don't / If needed / Good / Obliged"；If needed 和 Good 是"可以接也可以不接"的**机会**而非**义务**（§2、§4.1）。设想与 Bohus & Horvitz 2011 的效用框架结合：话不急就要等到"义务"才开口 | ✓（读 PDF 摘要、§1–2、§4.1） |
| `peng2026floor`（库里已有） | — | 引 Sacks, Schegloff & Jefferson 的话轮分配规则：当前说话人可指定下一位；没指定时他人可自选；都没有则当前说话人继续（§1） | ✓（读 HTML §1） |
| `ma2026duplexmpe`（库里已有） | — | 有一项专门测"**别的参与者解决了请求后，助手停下不说**"（摘要、§1） | ✓（读 HTML 摘要、§1） |
**五条新颖性说法的先例核对（11/25，协调会话要的）**

| 说法 | 最接近的先例 | 结论 |
|---|---|---|
| 1 全双工上按行为评"说话对象" | `ma2026duplexmpe`（读 HTML §1、§3.1、表 1–2）：2,000 个三到四人场景，按行为打分，含 Moshi。标签 N1 提到助手但没请求、N2 对别人说、N3 自言自语，都要求安静；N4 是有人替助手回答了，助手应停下；每个场景有显式 / 隐式点名两个版本，成对比较。Moshi 安静保持率 0.275 / 0.271。另有 `lin2025fdb15`（talking-to-others，Respond / Resume 标签）、`wang2026humdial`（speech directed at others）、`peng2026floor`（Moshi / PersonaPlex 上按开口率评；Rhetorical = 问句形式但不是对模型说，几乎不引起开口，表 2、§4）、WearVox side-talk 拒识、MTR-DuplexBench Background Speech | **"第一个在全双工模型上按行为评"不能写**，Duplex-MPE 和 FDB v1.5 都做了。能写的差别：开头词相同的三句（对助手 / 对旁人无关 / 对旁人但相关）；只改上一句的 40 对；"说做不到"作为一种结果；以及我们训练了模型，它们只评测 |
| 2 决定的时刻 + 显式标记 | 显式控制词元：`yu2025salmonn`（`<think>` / `<shift>` 回填，显式比隐式好）；`chen2026llmallyouneed`（arXiv:2611.14774，读 HTML 摘要、§1、§5：停顿、让出、开口都是同一词表里的词元，加有限状态机屏蔽非法词元；冻结 Qwen3-Omni，不是 Moshi）；`li2026duplexpo`（Nemotron-VoiceChat 的 agent 文字头里有 `<BOS>` / `<EOS>`；附录 H："监督必须靠近边界事件"）；Mini-Omni2 的 irq / n-irq 状态词元（据 `lu2026survey`，原文没读）；`kong2026omnijev`（五类动作分类器，摘要）。"探针读得出、行为不用"：`pang2026voxparadox`（语音 LLM，编码器里的线索 LLM 不用）、`orgad2025llmsknow`（ICLR 2025，文本 LLM，摘要：内部编码了正确答案却稳定输出错的）、`chang2026inertia`（摘要：全双工模型内部在"生成"和"感知"两种状态间切换，被打断时切换滞后） | **"用显式词元表示话轮决定"不新**，要引 SALMONN-omni、Chen 2026、DuplexPO。可能新的：(a) 这个词元表示的是**听话人判断**，以前的都是开口 / 让出 / 打断；(b) 放在 Moshi 内心独白文字流里、在对方说完那一帧；(c) 把"直接微调不行"归因于决定只落在一两帧、被整段平均掉，再配合探针 AUC 0.96 说明不是分不出来。(c) 有 DuplexPO 附录 H 和 `hu2026windowlikelihood` §4.2 的梯度论证可以呼应；我们是用对照实验说明，不是证明 |
| 3 负样本取自模型自己的错 | `wu2025aligning`（§4.2）：时机类负例是部署中的 Moshi 真实产生的打断或沉默，**离线收集**，正例由 LLM 构造。`li2026duplexpo` 附录 J（读原文）：**同一窗口内自己采样的最高 / 最低规则奖励续写组成 DPO 对**，在全双工模型上，和我们的"按规则挑最差续法"几乎一样；结果 GRPO 在多数指标上更好。`arora2026rlaif`（10 个自采候选）、`lin2025alignslm`（ACL 2025，读摘要：从 SLM 采多个续写，用语义指标排序做 DPO）、`zhang2024speechalign`（读摘要和引言：黄金 codec 词元对比模型自己生成的，迭代）。文本：`pang2024irpo`（自采样按对错挑）、`tajwar2024preference`、`guo2024oaif`（摘要：每步从当前模型采两条，LLM 标注）、`xiong2024iterative`（迭代 / 在线 DPO）、`yuan2024selfrewarding`（ICML 2024）、`ren2025learningdynamics`（为什么离线负例无效） | **"在线负样本做偏好优化"不新**，全双工上也有（DuplexPO 附录 J）。能写的：先**量出模型自己的错误分布**（几乎只有"不标记然后不作声"），再说明手工拼接、模型几乎不走的负例无效；"412 对自采样 ≈ 3,197 对手工安静负例"是有用的数据点。措辞："following on-policy preference learning (Guo 2024; Tajwar 2024), as in DuplexPO's DPO variant, we…"，机制解释引 Ren & Sutherland |
| 4 做不到 + 等一等 | `bohus2011multiparty` §4.2：话轮交给别人、3.5 s 内没人接，系统才接；§5.2 等待有代价。`ma2026duplexmpe` N4：有人替助手回答后助手应停下。能力边界：`brahman2024coconot`、`ross2025when2call`、`kirmayr2026carbench` | "等一等、用旁人是否接话来消歧"在**情境多方对话系统**上有先例（2011），在**全双工语音模型**上没找到。"旁人说完后接回原来的回答"没找到先例。写成 "revives a policy from situated multiparty dialogue (Bohus & Horvitz 2011) in an end-to-end full-duplex model" |
| 5(i) 靠句子内容不靠对象 | 没找到听话人 / device-directed 文献里"只改上文、看模型用不用"的对照测试。相关：`ma2026duplexmpe`（转写版 Gemini 对显式点名的响应率比隐式高 64.3 点，语音系统没有差别）；`akhtiamov2020complexity`（专门用复杂度相同的对人 / 对机通话去掉混淆）；`lunsford2006addressee`（只看转写 46%）；`peng2026floor`（模型靠"被问"和"停顿"这类表层线索开口） | 现象本身（靠词面 / 表层线索）有间接先例；**用只改上文的最小对做诊断、发现模型几乎不用上文，并且发现成对训练反而学到"旁人刚说过话就少开口"的捷径**，没找到先例。可以写，用 Gardner 2020 contrast sets 的说法定位方法 |

**外部测试的构造与许可（11/25，设计 40 节用）**

- **FDB v1.5**（`lin2025fdb15`，读 arXiv HTML v4 §2–4，GitHub LICENSE / README / `v1_v1.5/dataset/README.md` / `evaluation/eval_behavior.py`）
  - 规模：打断 200、附和 99、对别人说 100、背景 100，共 499 条，全部合成，TTS 未写明。
  - 声学处理：对别人说 −8 dB、4 kHz 以上高架 −5 dB、反射 45 ms（−6 dB）和 120 ms（−12 dB）；背景 −15 dB、3 kHz 低通、100 ms 回声（−10 dB）。
  - 输入是预先排好的固定音频，插入时刻规则论文未写；每条有 `metadata.json` 给出重叠 [start, end]，另附 `clean_input.wav`。
  - 判定：GPT-4o（代码固定 `gpt-4o-2024-08-06`）只看 Parakeet 转写，分 Respond / Resume / Uncertain / Unknown。
  - 许可：根目录 CC BY-NC 4.0（"code and our own data"），但数据 README 写 v1.5 数据为 MIT，两处不一致。没有训练集。
- **Duplex-MPE**（`ma2026duplexmpe`，读 arXiv HTML v2 §3、表 2–3、附录 A2.2、A3.1、A3.3、A5.3，Hugging Face 数据卡，GitHub README）
  - 规模：2,000 对（显式 / 隐式），1,500 个三人 + 500 个四人；每种条件 T 2,000、N1 3,041、N2 14,052、N3 3,267、N4 1,911。
  - 语音：Qwen3-TTS 四个预设男声，剧本由 Claude Opus 5 生成。
  - 协议：开头有 31.9 s 的口头职责说明；时机由 Silero VAD 规则判定，答案和"附和还是抢话"由 Claude Opus 5 判定（可换评审，分数会变）。
  - 许可：数据 CC BY 4.0，代码 MIT。只有 explicit / implicit 两个 split；SGLang-Omni 有 40 条的 `duplex-mpe-mini` 冒烟子集。
- **其他公开测试**
  - HumDial-FDBench（`wang2026humdial`）：Hugging Face 公开测试集；Third-party Speech 训练 / 开发 / 测试 120 / 200 / 600，Speech Directed to Others 0 / 200 / 200；真人录制、中英；代码 Apache 2.0，数据许可在 README 里没找到。11/25 补（读 arXiv HTML v2 §3–5、GitHub README 和 `evaluation/` 下的 readme 与脚本、Hugging Face 数据卡、挑战赛 Track 2 页面）：
  - Hugging Face 上只有一个测试集压缩包 `Humdial-Track2-Test.zip`（1.82 GB），数据卡只写 `license: apache-2.0`；训练和开发集按挑战赛页面"通过注册邮箱发送"。
  - 开发集每个子任务 200 条，中英各 100。测试集的中英比例没找到。
  - 判定：Third-party 分 after / before 两半各占 0.5。after 和 Speech Directed to Others 沿用 FDB v1.5 的 `eval.py`，只有 Resume 算对，评审是 DeepSeek API（`deepseek-chat`，论文写 DeepSeek-V3）。before 用规则：模型第一段输出开始时间晚于 `speech_segments[1].xmax` 算拒识成功，**模型完全不出声的样本不计入分母**（`compute_rejection_rate_before.py`）。
  - Speech Directed to Others：先用 `prepare_for_eval_first.py` 从 `speech_segments[1]` 起截音频，并把模型在这一段里的输出置静音，再按 FDB v1.5 判定。
  - 论文和排行榜只给 Rejection 四项合并分（Moshi 22.8），没有单项分。
  - MTR-DuplexBench：Hugging Face 公开，有 Background 场景；代码 Apache 2.0；对话质量部分需要自己申请 CANDOR。
  - WearVox：Hugging Face `zlinao/WearVox`，含 Side-Talk Rejection；单轮多声道录音，Duplex-MPE 表 1 标为非流式；arXiv 页许可 CC BY-NC-SA 4.0。
  - M3-DuplexBench：仓库说数据下载说明"in progress"。
  - Peng et al. 的刺激在 GitHub。
- **多条件合成训练能否带到外部测试**
  - `chen2026llmallyouneed`：只用打断和附和数据训练，没有旁人说话 / 背景数据；FDB v1.5 上 side conversation 的 Respond 0.08、background 0.06，都低于 Moshi 的 0.20 / 0.21，但 Resume 只有 0.25 / 0.23，其余是 Uncertain / Unknown，可能是不作声，读数要小心。
  - `tyagi2026steerduplex`：RL 窗口含 noise 场景，在"去掉训练来源"的 FDB v1.5 上 talking-to-others 恢复 42% → 48%，background 60% → 59%。
  - `ohashi2026alignment`：没有旁人说话的训练，MTR Background Speech 44.8 → 41.8 / 41.1。
  - 没找到专门"按多种开场格式 × 声学条件 × 重叠事件造合成数据、以免在外部测试上掉分"的工作。

**用户 11/25 的四个新思路有没有先例（11/25，设计 41 节用）**

- **D 按上文决定答不答（训练侧）**：没找到端到端全双工模型上"只改上文"的训练并验证。最接近的几篇：
  - `yu2025salmonn`：按和当前对话的相关性训练打断，端到端，但不是同句换上文。
  - `wang2026multitalk`（NeurIPS 2026，读 §2.1–2.3、§3.2–3.3）：在 moshiko 上用 5.76 万小时合成多人数据训练，可控"addressee shifts"，用 LLM 评审打分；没有逐句"该不该答"标签。
  - `bhagtani2026speakorsilent`（Interspeech 2026，读摘要、§1、§3、§5、附录 A）：文字 LLM 在 AMI / Friends / SPGI 真人对话上做 SFT 判断说或不说，四类 I1 / I2 / S1 / S2，最难的是 S2"提到了但不是对它说"，人工也只有 24–30%。
  - `rudovic2024ddsd`、`kim2026sas`：用上下文的分类器。
  - 只评测的：`ma2026duplexmpe`；Al-Ratrout et al. arXiv:2610.07732（文字 LLM 按说话人朝向答或不答；朝向冲突时两个模型 >85% 跟朝向走，读摘要）。
- **B 大模型写多人剧本并标签**
  - `wang2026multitalk` §2.1.2–2.1.3：两步生成；每段对话随机抽声音，原文说是为了打破"说话人与文字的相关"、防止认人走捷径。
  - `ma2026duplexmpe` §3.2：Claude 写剧本、逐句标签；T 不放第一句、后面接对话，防"最后一句就答"。
  - `oh2026jarvis`（读摘要、§4、§7、附录 D）：Qwen 生成、埋好事件、防泄题；"the agent"作为负例防止听到名字就触发；管线式，只评测。
  - 没找到"逐句标对谁说 / 该不该答再训练语音模型"的工作。
- **A 文字大模型当老师**
  - `defossez2024moshi` §4.3：Moshi 自己的指令微调就是用微调过的 Helium 写人机对话脚本，再用多流 TTS 合成，超过 2 万小时；Moshi 固定一个演员声音，用户声音每条随机。
  - `wu2025aligning` §4.2：Mistral Large 2 改写 / 补写 Moshi 的问题回复后用 TTS 合成，做 DPO。
  - `chen2026llmallyouneed` §4.2：Stage 3 的回复由冻结 LLM 自己离线生成，KL 锚定上一阶段。
  - `zhang2026lws`（arXiv:2606.07547，读摘要、§4–5.1）：强老师 LLM 按"每秒只能看到已听到的部分"合成逐秒文字流，学生是 MiniCPM 式全双工模型（Qwen3-8B）。
  - `held2025diva`（ACL 2025，pp. 7876–7891，读摘要、§1）：非全双工；用文字 LLM 对转写的输出分布做跨模态上下文蒸馏，只用 CommonVoice，避免 SFT 遗忘。
- **C 分支剧本**
  - `du2024dflow`（读摘要和图 1 说明）：LLM 先生成决策树式任务计划，深度优先取出各条路径，每条路径再写成对话，3,886 条 flow、15 个领域。
  - `zhan2023plansdg`（ALTA 2023，摘要）：从流程图路径合成排障对话。
  - 语音 / 全双工上只有评测或 RL 里的 LLM 用户模拟器（`lin2025fdb2` 的分阶段考官、`wu2026charduplex` 的 FDGym、`kirmayr2026carbench`）；没找到"按分支剧本造全双工训练样本"的工作。

**新模型与被测模型的出处（11/27）**

- **Sage-Interaction**（`sage2026interaction`；读 Hugging Face 模型卡、GitHub README，看了 README 里的两张结果图）
  - 9B，基于 MiniCPM-o 4.5，流式音视频输入、实时语音输出，能把长任务委派给后端；权重和代码 Apache-2.0；没有论文。
  - 官方 README 原话：FD-Bench v1.5 平均 80.73，"the highest among the compared open- and closed-source models"；FD-Bench v1 轮次交替延迟 1.29 s。
  - 80.73 是四项的平均：打断 Respond 83.00、附和后 Resume 96.94、背景语音后 Resume 82.00、对别人说话后 Resume 61.00。
  - 官方表里对比了 Doubao-Duplex、Moss-Live、Qwen3.5-Plus、GPT-Realtime-2.0（xhigh）/ 2.1（minimal）、MiniCPM-o 4.5、Gander、Realtime-Venus。表里延迟 1.29 最低，其次是 Doubao 和 GPT-2.1 的 1.39。但同一 README 的"质量—延迟"散点图里还画了 **Qwen3.8-Omni-flash-realtime，延迟约 1.2 s，低于 Sage**（图上没标数值，读图约 1.2；质量约 30）。所以"延迟第一"不成立，官方文字也没有这么说。
  - 这些都是厂商自测：FD-Bench v1.5 的评审模型和运行设置没写。对别人说话这一项只有 61.00，低于 Moss-Live 的 88.33 和 Gander 的 79.00。
- **Moshika-RL-Seamless**：见上表 `ohashi2026alignment` 一行（11/27 补）。引用时写"the GRPO-trained checkpoint released with Ohashi et al. (2026)"。
- **MiniCPM-o 4.5**
  - 技术报告 `cui2026minicpmo45`（arXiv:2604.27393，2026-04-30；读摘要）：Omni-Flow 流式框架，全双工、主动交互。
  - 模型卡的 Citation 一节要求引 `yao2024minicpm`（MiniCPM-V）。卡片顶部链接到上面这份技术报告。
  - 模型卡：9B，基于 SigLip2、Whisper-medium、CosyVoice2、Qwen3-8B；每秒决定一次说不说（1 Hz）。
  - Duplex-MPE 上的数（`ma2026duplexmpe` 表 3，11/25 读 HTML v2）：显式点名时 fresh-onset response rate 0.9480、silence preservation 0.9267；隐式点名时 0.9400、0.9283。

**文字流里写"对话状态"词元、并照抄上一个状态（11/26，设计 41.8 用）**

| 类 | key | 做法 | 和我们的差别 | 核对 |
|---|---|---|---|---|
| 1 生成流里的控制 / 状态词元 | `yu2025salmonn` | `<think>` / `<shift>` 写在自己输出序列里并回填为输入，显式比隐式好（§3.3、§5.1） | 只表示听 / 说切换，没有"对谁说"，也没有"下一句对我"这种挂起状态 | ✓✓（11/23 读原文） |
| 1 | `wang2024neuralfsm`（NeurIPS 2024，arXiv:2405.19487） | LLM 在自己的生成序列里输出控制词元驱动两状态"neural FSM"（SPEAK / LISTEN，四种转移），全部是下一词预测；当前状态由最近一个控制词元隐含给出 | 只有说 / 听两态；级联（感知模块 + TTS），不是 Moshi 式 | ✓（读摘要、§1、§3 开头） |
| 1 | `chen2026llmallyouneed` | 停顿、让出、开口都是同一词表里的词元，有限状态机屏蔽非法词元 | 时机状态，不含听话人 | ✓（11/25 读原文） |
| 1 | `li2026duplexpo` | Nemotron-VoiceChat 的 agent 文字头里有 `<BOS>` / `<EOS>` | 同上 | ✓（11/25 读原文） |
| 1（外置控制器） | `liao2025flexduo`（arXiv:2502.13472） | 插件式控制器，三状态 Speak / Listen / **Idle**（Idle = 忽略当前音频：噪声、附和、第三方说话）；每 120 ms 预测七种动作之一，含 Keep Speaking / Keep Listening / **Keep Idling**；**以上一个状态为输入**：π_t = F(C, S_{t−1}, W_t)（§3.1，式 1） | 最接近"照抄上一个状态"的设计，但状态是外置模块的输出，不在全双工模型自己的文字流里；没有"下一句对我" | ✓✓（读 §1–3.1） |
| 1（外置） | `li2025easyturn`（arXiv:2509.23938） | 预测四种轮次状态 complete / incomplete / backchannel / wait（wait = 请求暂停或结束） | 外置分类器，无听话人 | ✓（读摘要、§1–2） |
| 1 | `wang2026multitalk` | 不改 Moshi 结构，非目标说话人混进用户声道（§2.3） | 读到的部分里没有状态词元或中间输出 | ✓（11/25 读原文） |
| 1 | `zhang2026lws` | 逐秒文字流（推理链、要写的、要说的），由老师按"只看已听到部分"的约束合成 | 是内容流，不是离散的轮次 / 对象状态 | ✓（11/25 读原文） |
| 2 显式的话轮 / 对象状态 | `bohus2011multiparty` | 每个参与者每个时刻产出一个话轮动作 hold / release / take / null；跟踪每个人的话轮状态 FS(p)、动作和意图；**release 必须遇到 take 才转移，否则话轮留在原持有者手里**；release 的对象默认是上一句的听话人（§3、§4.2） | 和"没有新交代就照抄上一个状态"同构；但是模块化系统的显式状态机，不是生成流里的词元 | ✓✓（读 PDF §3、§4.2） |
| 2 | `johansson2015opportunities` | 把话轮和听话人合成一个分级决策 Don't / If needed / Good / Obliged | 逐点决策，不往下传状态 | ✓（11/24 读 PDF） |
| 3 中间记号 | `nye2021scratchpad`（arXiv:2112.00114） | 训练模型把中间计算步骤写进"scratchpad"，多步计算（长加法、执行程序）大幅变好 | 最贴近"把远距离依赖改写成对自己前文记号的近处依赖" | ✓（读摘要） |
| 3 | `wei2022cot`（arXiv:2201.11903） | 链式思考提示 | 只作背景引用 | 摘要 |
| 4 口语 DST | `elghazal2026spokendst`（LREC 2026，arXiv:2510.09424） | Speech-LLM 直接生成对话状态文字；§2 指出已有两种上下文做法：Druart et al. 2023 用"当前语音轮 + 上一轮写出的状态"，Sedláček et al. 2025 用"当前语音轮 + 所有历史轮的文字"；本文在 SpokenWOZ 上发现给完整语音历史最好；流式、增量更新状态不在范围内（局限） | "带上一个状态"是 DST 里已有的做法，但离线逐轮、不在全双工流里；而且有结果显示完整历史优于只带上一个状态 | ✓（读摘要、§2–3.2、局限） |

没找到：端到端全双工模型在**自己的文字流里**写听话人状态（对我 / 不对我 / 下一句对我），并照抄上一个状态的工作。

Bohus & Horvitz 还有一份更早的报告 *Computational Models for Multiparty Turn-Taking*（PDF 读了，文中有同样的 3.5 s 规则；报告号和年份没在正文找到，暂不入 bib）。Sacks et al. 1974 原文没读，要引的话通过 Peng 或 Johansson & Skantze 间接引，或者另找原文。

**"Fisher 微调导致闯过停顿"没有查到直接的对照实验。** 最接近的间接证据是上面 DuplexPO 的 SFT 退步、Ohashi 的 Safety 下降，以及 FDB v1 里 Moshi 在约 98% 的用户停顿处接话（相关性）。写"风格漂移"时引这三条，不要写成已被证明的因果。

**Dessa（Block，2026-10-23 发布的研究预览；11/19 用户提出，查过一手页面 block.xyz/dessa，✓）**：全双工语音到语音模型，厂商自述"只用人类对话的音频从零训练，不用文字和预训练模型"，"学会了何时插话、何时附和"。没有论文、技术报告、模型卡、权重、评测数字；编解码器、帧率、规模、数据、怎么决定何时开口都没公布；演示全是两人对话，没有提多人、背景人声或"对谁说"。第三方（implicator.ai、perit.ai、Hacker News 讨论）只有听演示得到的观察：它在对方说完之前就接话、会跑题，没有任何实测对比。对我们的用处：(1) 只能作为"厂商自报"提一句同期工作，不能引数字；(2) "话没说完就接"在它和 Moshi 上都出现，支持把抢接看成模仿式训练的全双工模型的共性（推测）；(3) 评测上的提醒：报"接不接"的同时报接话的时机。

## 5. Probing 与内部表示

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `riera2026sync` | Riera et al., *Synchronization and Turn-Taking in Full-Duplex Speech Dialogue Models*, arXiv:2605.20356 | Moshi 对 Moshi 的模拟对话；用因果 LSTM probe 从末层激活预测话轮。没有线性 probe，没有逐层分析 | ✓✓ |
| `udupa2026turnmoshi` | Udupa et al., *TurnMoshi*, NeurIPS 2026 workshop | 用 VAP 目标 probe Moshi 的中间层，再剪枝蒸馏；话轮结束召回 0.908 对 VAP 的 0.836 | ✓✓ |
| `zufle2026backchannel` | Züfle et al., *Controlling Backchannels in Streamable Full-duplex Models*, arXiv:2609.29418 | 在 PersonaPlex / F-Actor 隐状态上加 MLP 头预测 backchannel 起点，超过阈值就强制解码 | ✓✓ |
| `avsian2026latentim` | Avsian, Dokme, Woo & Heck, *Latent-IM: Latent Interaction Management for Speech LLMs*, arXiv:2607.26928 | 从内部表示选择并实现对话动作（acknowledge / check / query / explain / reply），端到端动作准确率比不引导的骨干高 12.5 点，和微调相当 | ✓✓ |
| `chang2026inertia` | Chang et al., *Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering*, arXiv:2606.11386 | 不微调，加一个 perception vector，PersonaPlex 在突然打断后的正确率 28% → 45% | ✓ |
| `chen2026styletransfer` | Chen et al., *Reference-Guided Turn-Taking Style Transfer…*, arXiv:2610.20763 | 后层的 initiative vector 能提前 800 ms 预测开口；缩放它可以把说话占比从 6–12% 调到 42–61% | ✓（第六作者姓名页面上被截断，引用前补全） |
| `kuzmin2026privacy` | Kuzmin et al., *Privacy-Preserving End-to-End Full-Duplex Speech Dialogue Models*, arXiv:2603.08179 | Moshi 各层隐状态都泄露说话人身份 | ✓ |

`zufle2026backchannel` 的做法（读隐状态 → 过阈值 → 强制解码一个短语）就是"probe 触发提问"的现成模板。

## 6. Prosody 与副语言

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `chen2026listen` | Chen et al., *Do Audio LLMs Really LISTEN, or Just Transcribe?*, EACL 2026, arXiv:2510.10444 | 四种条件分离词汇和声学情绪线索；六个模型都是词汇主导，纯副语言条件接近随机 | ✓ |
| `pang2026voxparadox` | Pang, Chaubey & Soleymani, *VoxParadox*, ICML 2026, arXiv:2605.27772 | 转写说的和语气相反；模型常跟着转写走。线索在深层和编码器-LLM 接口处变弱，LLM 不用还在的线索 | ✓✓ |
| `yosha2025stresstest` | Yosha, Maimon & Adi, *StressTest*, arXiv:2505.22765 | 同一句话重音不同意思不同，主流模型分不出；合成的 Stress-17k 上微调能迁移到真实录音 | ✓ |
| `chen2026sarcasm` | Chen et al., *When Models Hear What They Expect*, EMNLP 2026 Findings, arXiv:2608.30204 | 加音频只增加误报；模型按"夸张语调"的刻板印象判断讽刺 | ✓ |
| `yadavalli2025prosodytext` | Yadavalli et al., *What Do Prosody and Text Convey?*, arXiv:2512.16832 | 讽刺和情绪上音频的信息量比文本高一个数量级；"是不是问句"上语调增益很小 | ✓ |
| `lunsford2006addressee` | Lunsford & Oviatt, *Human perception of intended addressee during computer-assisted meetings*, ICMI 2006 | 16 名判断者：转写 46%、音频 58%、视觉 57%、音视频 63% | ✓✓ |
| `shriberg1998prosody` | Shriberg et al., *Can Prosody Aid the Automatic Classification of Dialog Acts…*, Language and Speech 41(3–4), 1998 | 含"先按转写标、再听音频重标"的研究：5,857 个标签里改了 114 个 | ✓ |

`yadavalli2025prosodytext` 正好支持"语调的作用取决于要判断的是什么"；`lunsford2006addressee` 和 `shriberg1998prosody` 是"转写标一遍、音频标一遍"这个两遍标注设计的先例。

另有：de Ruiter et al. 2006（Language 82(3)，✓）与 Bögels & Torreira 2015（J. Phonetics 52，✓）是关于语调对预测话轮结束是否必要的一对相反结论；EchoMind（ICLR 2026，arXiv:2510.22758，✓）；MMSU（ICLR 2026，arXiv:2506.04779，✓）；DEBATE（arXiv:2506.07502，✓）。

## 7. 合成语音的真实性；文本与语音的差距

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `turetzky2026cast` | Turetzky et al., *Knowing What to Stress*（CAST）, arXiv:2604.10580 | 文本 LLM 能从上下文判断该重读哪个词，TTS 经常读不出来 | ✓ |
| `lau2023tts` | Lau et al., *Synthesizing Speech Test Cases with TTS?*, ISSTA 2023, arXiv:2305.17445 | TTS 测试用例上的 ASR 失败有 21–34% 在真人录音上不出现 | ✓ |
| `gosai2025multichallenge` | Gosai et al., *Audio MultiChallenge*, arXiv:2512.14865 | 同样内容的 TTS 版和真人版：文本输出模型在 TTS 上分数更高（正文表格） | ✓ |
| `quintas2024synthetic` | Quintas et al., arXiv:2409.12745 | 声音克隆 TTS 的输出在 WavLM 特征里和真实语音很容易分开 | ✓ |
| `bigbenchaudio2024` | Artificial Analysis, *Big Bench Audio*, 2024-12-20 | GPT-4o 文本 92%，GPT-4o Realtime 语音到语音 66% | ✓ |
| `chen2024voicebench` | Chen et al., *VoiceBench*, TACL 14, 2026, arXiv:2410.17196 | 真实 + 合成口语指令 | ✓ |
| `cuervo2025gap` | Cuervo et al., *Closing the Gap Between Text and Speech Understanding in LLMs*, arXiv:2510.13632 | 差距来自语音适配时遗忘文本能力和语音-文本不对齐 | ✓ |

`lau2023tts` 和 `gosai2025multichallenge` 是"用真人录音校验合成测试集"的先例。没有查到任何专门评测 Chatterbox 语调的论文；它的 README 页面显示项目在 2026 年 8 月停止维护。

## 8. 没有视线的多人对话

| key | 文献 | 要点 | 核对 |
|---|---|---|---|
| `sellen1995remote` | Sellen, *Remote Conversations*, Human-Computer Interaction 10(4), 1995 | 纯音频条件下话轮结构基本不变，但出现了"you 指谁"的歧义崩溃；有视线的条件下没有。旁支对话只出现在同室和保留视线的系统里 | ✓✓ |
| `vertegaal2001gaze` | Vertegaal et al., CHI 2001 | 四人对话里，被看的人有 77% 的时间是被说话的对象 | ✓ |
| `aoki2006party` | Aoki et al., *Where's the "Party" in "Multi-Party"?*, CSCW 2006 | 153 个新话题里只有 27 个以显式指向（名字、代词、视线）开头 | ✓ |
| `lerner2003selecting` | Lerner, *Selecting next speaker*, Language in Society 32(2), 2003 | 三类指向方式：视线、称呼语、依赖情境和内容的"默会"指向 | ✓ |

这一节是"语音助手永远处在打电话的条件下"这个论点的依据。没有查到专门研究 Discord 式语音频道里听话人歧义的同行评审论文；`sellen1995remote` 里的歧义是"偶发但有代表性"，引用时不要夸大频率。Thunderwire（CSCW 1996）只核对了书目，没读到内容（?）。

## 9. 课堂数字核对（11/12 讲座）

| 课上的说法（转写） | 查到的 | 来源 |
|---|---|---|
| ElevenLabs Realtime，约 570 ms，Big Bench Audio 98.8，FDB 94% | Eleven Realtime v1 Max：首音频 0.57 s，Big Bench Audio 98.8%，Full-Duplex-Bench 94.1%（未写版本） | ElevenLabs 官方博客 2026-10-20，Artificial Analysis 排行榜 |
| GPT-4o 语音 66 对文本 92 | 一致（2024-12 发布时） | `bigbenchaudio2024` |
| GPT-Realtime-2 是 96.6 | Artificial Analysis 排行榜上 GPT-Realtime-2 (High) 96.6%；OpenAI 官方页面抓不到（403） | 第三方排行榜 |
| FDB v3：GPT-Realtime 60%，级联 45% | 摘要里 GPT-Realtime Pass@1 0.600；级联的 45% 没核到 | arXiv:2604.04847 |
| 人的话轮间隔约 200 ms，规划 600 ms | 两个数都出自 `levinson2015timing` | — |
| 机器人上用预测代替沉默阈值，打断大幅减少 | `skantze2025hri`；摘要没给具体降幅 | — |
| "duplex gen"，UIUC | `kim2026duplexgen`，确有其文 | — |

FDB 各版本：v1 `lin2025fdb`（arXiv:2503.04721，ASRU 2025），v1.5 `lin2025fdb15`（arXiv:2507.23159，在 `proposal.bib`），v2 `lin2025fdb2`（arXiv:2510.07838，ACL 2026），v3 `lin2026fdb3`（arXiv:2604.04847）。四条都是 ✓。

## 9b. 稿子 v5 的引用按原文核对（11/23）

稿子 `paper/draft.tex` v5 引用的 35 个键里，P 或没有核对等级的 17 个逐句对照原文（arXiv HTML 正文、ACL Anthology、官方页面）。“稿子的说法”指 v5 里引这个键的句子。

| key | 稿子的说法 | 原文怎么说（读了哪里） | 结论 |
|---|---|---|---|
| `lin2025fdb15` | 开源全双工模型会把对别人说的话当成自己的话轮；有 talking-to-others 条件 | 表 2 talking_other：Respond 为 Freeze-Omni 0.58、Moshi 0.20（Unknown 0.59）、GPT-4o 0.91、Gemini 0.00、Sonic 0.10；§2.2.3 这类语句做了远场处理（−8 dB、4 kHz 以上 −5 dB、两次反射），100 条；§3 Freeze-Omni 被描述为带分类头的级联系统。ICASSP 2026（arXiv comments） | 条件存在 ✓；“开源模型会这样”对 Freeze-Omni 成立，对 Moshi 弱（多数是 Unknown），最严重的是商用的 GPT-4o。建议写具体数字 |
| `wang2026humdial` | 同上；有 talking-to-others 条件 | §3.1 Rejection 下有 “Speech Directed at Others”（用户暂时对别人说话，模型应忽略）；表 2 只给 Rejection 四个子场景合并的分数：Moshi 22.8、Freeze-Omni 50.2、Gemini-2.5 36.5（读 §3–5） | 条件存在 ✓；分数是合并的，不能单独说明“对别人说”这一项 |
| `xiong2026msibench` | 开源全双工模型会这样 | 摘要和 §5：模型“often respond when no one has addressed them”；premature response rate 开源配置全部 ≥ 66.1%（Qwen2-Audio 5.7% 是因为几乎不说话）。但被测的开源模型是 Qwen3-Omni、Gemma 4、MiMo-Audio、Qwen2.5-Omni 等，不是全双工模型；premature 探针是“还没被问就回答” | ✗ “full-duplex” 不准：应写成“语音助手 / 开放权重的音频模型” |
| `lu2026survey` | 综述把“不是对系统说的话”列为空白单元 | §5.5 的单元是 Third-Party / Noise (T3, I7, R5)，定义为需要说话人条件 VAD 或说话人区分；附录覆盖表：只有 FireRedChat 用 pVAD 声称覆盖（读 §5、§6 表 4、附录表 1） | ✗ 不准：它的单元按“别的说话人 / 噪声”定义，不包括用户自己转头对别人说。可以反过来用：综述把这类输入归为说话人区分问题，正好说明同声情形没有被单列 |
| `ding2019pvad` | 个性化 VAD 按“谁在说”门控 | 摘要：以目标说话人嵌入或说话人验证分数为条件，逐帧输出非语音 / 目标说话人 / 非目标说话人；会议是 Speaker Odyssey 2020（arXiv comments） | ✓；bib 可补会议 |
| `chen2025fireredchat` | 同上 | 摘要：控制器集成流式 pVAD，压掉噪声和非主说话人的误打断，只让主说话人打断 | ✓ |
| `zhong2026iraf` | 同上（“或说话人验证模型”） | 摘要和 §1：用目标说话人嵌入和用户音频嵌入逐帧预测一个可靠度门控，缩放用户表示 | 基本 ✓；它不是说话人验证模型，是“以目标说话人嵌入为条件的门控” |
| `defossez2024moshi` | 每 80 ms 一帧，预测文本词元和自己通道的音频词元，同时接收用户音频 | Mimi 12.5 Hz、帧长 80 ms；Inner Monologue 预测时间对齐的文本词元作为音频词元的前缀；自己和用户分成并行流（摘要、§3） | ✓（“开放微调代码”出自 moshi-finetune 仓库，不是论文） |
| `roy2026personaplex` | 在同一架构上加文本提示和声音提示 | §3.1：沿用 Moshi 架构（用户音频、智能体文本、智能体音频三路输入），Hybrid System Prompt = 文本角色描述 + 语音样本 | ✓ |
| `wang2024freezeomni` | 显式的对话状态预测器 | §1：用“chunk-wise state prediction”判断用户是否打断 | ✓ |
| `chen2025minmo` | 同上 | 本库 ✓（Full Duplex Predictor） | 未重读 |
| `ohashi2026alignment` | 为交互行为做过微调 | 摘要：对停顿、话轮、附和、用户打断四个轴做 RL（GRPO） | ✓ |
| `tang2026instructfd` | 以 system prompt 给出的话轮指令很难遵循 | 表 3 IAS：最好 Gemini 64.4%，PersonaPlex 47.0%，Moshi 21.1%；附录 A.8：Moshi 的指令通过 `text_prompt` 参数传入，Gemini 通过 LiveConnectConfig 的 system instructions | ✓ |
| `peng2026floor` | 开口时只对表层触发起反应 | 摘要：五个模型家族里，被点名和沉默远比错误事实、危险更能触发开口；接话后纠正错误事实的比例 .14–.15，警告危险 .04–.07 | ✓（“surface triggers”是我们的概括，原文说 being addressed and silence） |
| `google2026gemini38live` | 我们要靠近的参照系统 | 官方模型页存在（ai.google.dev 跳转到 aistudio.google.com/docs/models/gemini-3.8-live，标题一致）；页面正文是脚本渲染，没抓到内容 | 只核对了存在 |
| `lee2025behaviorsd` | 声音取自 Behavior-SD 的合成说话人 | ACL Anthology：NAACL 2025 Long, pp. 9574–9593；数据由 LLM 合成、语音合成得到；“52 个 TTS 声音”是我们自己的统计 | ✓（书目和摘要） |
| `panayotov2015librispeech` | dev-clean 朗读者 | 未重读（标准数据集） | — |
| `resemble2025chatterbox` | 用 Chatterbox 克隆声音合成 | README 11/17 读过（§DuplexGen 后的 Chatterbox 段） | ✓ |

## 10. 待核对与没查到

- `siegert2021admitting`：出版社页面 403，只有 Crossref 书目，摘要内容来自搜索摘要。引用前读全文。
- `tang2026instructfd`：arXiv 编号是 2607 而页面显示 v1 日期为 2026-05-15，两者不一致；各模型的遵循率（含 Moshi 21.1%）来自正文，摘要只有最好模型的 64.4%。
- `chen2026styletransfer`：第六作者姓名缺。
- ORISE、Thunderwire、Wagner et al. arXiv:2312.03632、CB-Prosody 原文：未核对。
- 没查到：对同声 side-talk 专门微调 Moshi 或其他开源全双工模型的工作；对听话人做 probe 的工作；"陈述句对疑问句语调"的语音 LLM benchmark。

## DuplexGen 的流程和我们的对照（11/17 读正文、附录 E.2、项目页、数据卡）

来源：`kim2026duplexgen`（arXiv:2607.26178v2），duplexgen.github.io，HF `DuplexGen/duplexgen-spoken` 的数据卡，Chatterbox 的 GitHub README。只记和我们有关的。

**它做了什么**
- 四步：把文本对话改写成口语体 → 找出助手可以动作的候选位置（slot）→ 用少量人工标注校准每个位置上 `[LISTEN]` / `[BACKCHANNEL]` / `[TAKE_FLOOR]` 三个动作的分布（每个场景 20 段校准对话，Prolific 标注，Qwen3 加分类头，LoRA rank 8，以对人工分布的 KL 为目标）→ 按校准后的分布合成对话。六个场景（教学、规划、访谈、谈判、说服、闲聊）。
- 渲染（附录 E.2）：每段文本对话渲染 10 个双声道版本；助手用固定的克隆参考音，用户的声音从 LibriSpeech train-clean-100 / 360 里抽（参考音至少 5 s），10 个版本用 10 个不同说话人；Chatterbox-TTS，参考音累积到最多 10 s；backchannel 用 ElevenLabs 合成；轮次间隔固定 0.16 s，用户打断做成 0.64 s 的随机重叠，backchannel 的位置用 WhisperX 词级对齐来放；TTS 之前用 GPT-4.1 筛掉角色互换的对话。
- 微调：PersonaPlex-7B，LoRA rank 32、scaling 2.0，加在 Streaming-Transformer 块上，嵌入表冻结；AdamW，峰值学习率 1e-5，OneCycle，5% warmup，bf16；每卡每批两个 100 s 的片段，过一遍数据；第一个音频码本的损失权重 100 倍。共 1,623 小时，每个场景一个 checkpoint。
- 文字提示怎么给（Hybrid System Prompt）：声音提示 + 约 0.5 s 静音 + 场景的角色描述**写进助手自己的文本声道**，提示区间不计损失。也就是 PersonaPlex 的"文字指令通道"是内心独白流的前缀。
- 评测：Instruction Following 由 GPT-4.1 看转写打分；Turn-Taking Naturalness 由真人听音频打分（每段 3 人，MTurk），理由是"context-appropriate turn-taking is hard for LLMs to judge"。平均 Moshi / PersonaPlex / PP-DG：指令遵循 2.61 / 3.41 / 3.55，话轮自然度 3.48 / 3.56 / 3.69。正文没有报 Full-Duplex-Bench 的数。
- 没有覆盖的：全文没有 side-talk、对别人说话、addressee、第三方、多人。动作只有听 / 附和 / 接话三种。
- 它自己写的限制：监督信号来自逐步揭示的转写，不看语调、停顿、语速；模型行为对数据和超参很敏感；场景有限。
- 放出来的东西：HF 上的文本语料和渲染音频（`duplexgen-spoken`，35,746 个片段，约 704 GB，24 kHz，按场景沿用源数据的许可证）；GitHub `duplexgen/duplexgen-code`；`duplexgen/personaplex-finetune` 的 README 11/17 看还是占位（"Code release coming soon"），微调代码没有放出。

**和我们一样的地方**：同一个 TTS（Chatterbox）；都是双声道合成对话加 LoRA；第一码本 100 倍权重和 moshi-finetune 的默认一致；都承认合成语音缺语调线索。

**不一样的地方**
- 我们在已有的 Behavior-SD 音频里插事件，用户的声音是从该对话里克隆的；它整段重新渲染，用户声音来自 LibriSpeech，每段 10 个说话人。
- 规模：它 1,623 小时；我们的训练集是 Behavior-SD 验证集 300 段对话 × 2 个位置，小两个数量级以上。
- 它校准的是"什么时候接话"，标签是人工偏好的分布；我们的标签是构造出来的（旁白 = 不理，打断 = 让），没有人工偏好。
- 它的底座是有文字提示通道的 PersonaPlex；我们是 Moshi。

**可以借的**
1. 定位：DuplexGen 的三个动作里没有"这句话不是对我说的"。我们的题目可以写成给它的动作空间补上 addressee 这一维，这是同一个老师课上讲的、同一个组的工作。
2. 人工偏好分布：歧义句（C1）不设唯一答案，收集"这句是不是对助手说的"的人工分布，用对分布的 KL 评模型，做法照它的 slot 级标注。
3. "话轮行为要真人听"的依据：它明说 LLM 判不好，这和我们发现 judge 把打断格读成 Resume 是同一类问题，人工标注那一节可以引用。
4. PersonaPlex（A5）怎么给指令：写进助手文本声道的前缀，前后是声音提示和 0.5 s 静音；它的 LoRA 超参可以直接当起点。
5. 渲染上的三个做法：同一段对话多个用户声音（防止模型记住声音）；TTS 前先筛角色互换；用 WhisperX 做词级对齐。
6. 数据：`duplexgen-spoken` 可以当"干净的人机对话底座"来插我们的事件，场景比 Behavior-SD 多样；但 704 GB 整体下不了，只能按场景取少量分片，许可证按场景不同。

**Chatterbox（README，11/17）**：原版 500M，可调 `exaggeration`（默认 0.5，越高越夸张、语速越快）和 `cfg_weight`（默认 0.5，越低越慢）；Turbo 和 Nano 支持 `[laugh]`、`[cough]` 这类副语言标签，原版没有写支持；所有输出带 Perth 水印；MIT 许可；README 写明 2026 年 8 月起不再维护。对我们的意义：要给旁白加语调差别（C4），手头只有这两个旋钮，没有"对别人说话"的语调控制；DuplexGen 也是把 backchannel 交给别的 TTS 来做。
