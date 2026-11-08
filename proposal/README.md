# 提案（2026-11-05 已提交）

初稿 2026-11-03；11/4–11/5 由 Zimo 对照作业要求修改并提交；本文件 2026-11-07 更新。

| 文件 | 说明 |
|---|---|
| `proposal_submitted_2026-11-05.pdf` | 提交到 Gradescope 的版本：正文 2 页整 + 参考文献第 3 页（17 条引用）。原文件名 `ece6256_final_project (2).pdf`，11/7 改名 |
| `proposal.tex` | 正文，与提交版一致（commit 0e29f20），`\usepackage[final]{acl}`（显示作者，不带行号） |
| `proposal.bib` | 20 条，正文引用 17 条；ohashi2026alignment、veigel2026conformbench、xie2022correctable 已不再引用，留着给 milestone 的 Background 用 |
| `acl.sty`, `acl_natbib.bst` | 官方 ACL 模板文件，取自 github.com/acl-org/acl-style-files @ d5adc82（2026-06-29）；和 tex/bib 一起上传 Overleaf 即可 |
| `build.sh` | 一键编译（需要 pdflatex + bibtex），输出 `proposal.pdf`。这个输出已加入 `.gitignore`，不要提交；对外以上面的提交版为准 |

11/7 用当前 tex 重新编译核对过：3 页（正文 2 页 + 参考文献），无 overfull，bibtex 无警告，与提交版一致。

## 状态和下一步

- **11/5 已提交。** 作业说明：一周内给反馈（约 11/12），部分组可能被要求 re-scope。
- **提案里承诺的第 1 周（到 11/12）**：三模型基线 + 两个 side-talk 门控跑在 FDB v1.5 和 HumDial 上、G0、LoRA smoke test、合成数据 v0。
- **11/19 milestone**：4 页 ACL + 参考文献。要有 Introduction / Background 草稿、跑起来的 baseline 和至少一个真实结果、相对提案的变化和最后三周的计划。
- 分工：提案第 6 节按人写了四块，那是给老师看的；实际按"谁有空谁推进，一起同步一起讨论"来。实验会拆成多个脚本分给四个人在 PACE-ICE 上并行跑，把每个人的额度都用上。

## 11/4–11/5 修改记录（Zimo，对照作业要求）

- 标题区加 "Anchored in"（Unit 6 Voice L18–L21；Unit 7 Multi-agent–human L22–L23）。
- 第 6 节分工写了具体人名；补了算力一段（L40S 推理、H100 LoRA 的 GPU 小时和 API 费用，都是粗估，不必当真，PACE-ICE 也没有硬性额度）和第 5 周（海报 12/3、论文 12/8）。
- 新增多轮测试集 (v)：200 段 held-out Behavior-SD 对话（1–2 分钟），每段 2–4 次同声音 side-talk、1–2 次真打断；按 session 打分（全对率、累计误答、话题恢复由 LLM 判）。
- 真人录音集 (iv) 限定为四位作者自己录（避开组外数据需提前批准的规定）。
- 新增两条直接针对 side-talk 的基线门控：呼语规则（pilot 的"三词内逗号"规则）、ASR + 本地 8B LLM 受话人分类器。条件从 6 个变 8 个。
- H2 改为"side-talk onset rate（VAD 判定的开口率）至少减半，真打断漏检 ≤5 点"，主指标名称全文统一。
- 摘要 "three 2026 benchmarks" → "three recent benchmarks"（FDB v1.5 是 2025 年）。
- 第 5 节补 FDB 单一 TTS 用户声音的混杂说明（voice-matched AUC 0.61）。
- 为压回 2 页删掉：Kyutai interactivity alignment 一句、G0 的 "It ports pVAD/IRAF to an open model" 一句、Plan B（ConFormBench）整段；fallback 改为"所有非 LoRA 条件 × 五个测试集"的测量论文。Plan B 的材料仍在 `../选题建议-2026-11-02.md` §8–9 和 `../pilot_B/`。
- 补 6 条引用（见下表）。

## 引用核对记录（"team-verified citations" 的依据）

| bib key | 核对方式 |
|---|---|
| defossez2024moshi, roy2026personaplex, lin2025fdb15, wang2026humdial, xiong2026msibench, lu2026survey, zhong2026iraf, chen2025fireredchat, ohashi2026alignment, antgroup2026venus | arXiv API 按编号拉取，标题和作者与返回一致（2026-11-03） |
| lee2025behaviorsd | HF 数据卡 `yhytoto12/behavior-sd` 自带 bibtex：NAACL 2025，aclanthology 2025.naacl-long.484（2026-11-03） |
| wang2024freezeomni, desplanques2020ecapa, ding2019pvad, openai2024gpt4o | arxiv.org/abs 页面 citation meta，标题与作者一致（2026-11-04 Zimo；2026-11-07 复核） |
| panayotov2015librispeech | Crossref DOI 10.1109/ICASSP.2015.7178964：标题、作者、pp. 5206–5210 一致（2026-11-04；2026-11-07 复核） |
| resemble2025chatterbox | github.com/resemble-ai/chatterbox 可访问（2026-11-04）；年份 2025 未核实 |
| google2026gemini38live | ai.google.dev 模型页：proactive audio "permanently enabled"；capabilities 页原话 "can proactively decide not to respond if the content is not relevant"（2026-11-03 访问） |
| veigel2026conformbench, xie2022correctable（已不在正文引用） | ACL Anthology：2026.emnlp-main.2137；2022.emnlp-main.56，pp. 876–889 |

正文里数字的来源：FDB v1.5 的 respond 率（GPT-4o .91、Freeze-Omni .58、Moshi .20 + .59 unknown）和 "must strengthen addressee detection" 出自 2507.23159；"not shown solved" 出自综述 2606.19453；Realtime-Venus 88% 出自 2609.13814；Table 1 和 AUC 0.9998、88–92%、99/100 出自 `../pilot_R/runs/similarity/` 与 `runs/g0/`；voice-matched AUC 0.61 出自 `../pilot_R/runs/similarity/voice_matched.json`（AUC_A_vs_C = 0.6118）。第 6 节的 GPU 小时和 API 费用是粗估，没有出处，实际用量以跑出来为准。论文引用的数字组内提交前再各自翻一遍原文。

## 正文结构（提交版）

1. Problem and gap：survey + 三个评测只测不治；闭源（Gemini 3.8 Live、Realtime-Venus）已交付但无方法；开源方案全是说话人身份门控；FDB v1.5 的两格（不同声音 bkg_speech vs 同声音 talking_other）说明身份门控只能解一半。
2. RQ1–RQ3 + H1–H3：身份门控能解哪一格；LoRA 能否把同声音 side-talk 的开口率减半且真打断漏检 ≤5 点；学到的是词汇线索还是声学线索。
3. Proposed system：Moshiko-7B LoRA；基线 PersonaPlex-7B、Freeze-Omni、呼语规则、ASR+LLM 门控；G0 身份门控（无训练）；Behavior-SD + LLM 插话 + Chatterbox 声音克隆 + 三种声学条件的数据管线。
4. Experimental design：五个测试集（FDB v1.5、HumDial、自建去捷径集、四人自录、多轮 session）；八个条件；主指标 side-talk onset rate；per-session 指标；配对 bootstrap，三个 LoRA 种子，2×2 线索消融。
5. Pilot evidence：Table 1 + 两个捷径 + 单一声音混杂的 caveat。
6. Plan, roles and feasibility：周计划、四人分工（有名字）、算力估算。
7. Risks and fallback：三条风险；LoRA 失败时的测量论文退路。
