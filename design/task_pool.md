# 任务池（2026-11-16）

谁有空谁领，不按人分。领之前在群里说一声，避免两个人做同一项。每项写了目标、需要什么、怎么做、交什么。"状态"一栏：**可领** = 现在就能开始；**待脚本** = 脚本还在准备，准备好后能直接跑；**待定** = 要花钱或占 GPU，团队定了再做。

背景结论（详见 `clarify_once.md` 4.5 节和各 README）：信息在词里（文本模型 90% 以上），在 Moshi 的隐状态里（probe 0.98–1.00），行为没用上（同距离分离度 −10）；微调学到的是"远就不理"；音频里澄清一次不改变行为。下面的任务分三类：把问题做成普遍的（A）、把信息用起来（B）、补效度和写作（C）。

GPU 任务建议用自己的 ICE 配额跑：仓库所有者的账户文件数（11/19 17:50 约 91.5 万 / 100 万）和磁盘（约 281 / 300 GB）都接近上限，大目录跑完就归档到本地再删。

## 现状和现在可领的（11/19 晚更新；下面 A / B / C 各节里更早的状态以本节为准）

**做到哪了**（正式集 60 段、六格；分离度 = 插话回应率减四格旁白回应率的平均；详见 `dialogue_test.md` 11–20 节）：

| 系统 | 分离度 | 说明 |
|---|---|---|
| Moshi（base） | +6 | 旁白和插话一样接 |
| PersonaPlex，默认提示 / 加指令 | 约 0 | 给 Moshi 架构一个文字入口不够 |
| Gemini 3.8 Live，默认 / 带系统指令 | +27 / +83 | 参照上限（同一口径重算，11/19 晚） |
| LoRA 四个版本（成对、平衡、不平衡、帧加权） | +19 到 +29 | 主要学到"少接" |
| 探针门控（base，不训练），理想 / 在线 | +66 / +55 | 探针 AUC 0.98；不比只看文字的门控好 |
| LoRA 重排目标（先停下听、句末再决定），不带标记 / 带标记 / 再给第一个词加权 | +51 / +50 / +57 | 标记自己的 AUC 0.96；插话回应率 63 / 58 / 74%（base 85%） |

**还要做的实验**（设计和 GPU 作业目前由协调会话和老会话在仓库所有者的 ICE 账号上跑；想接手其中一项的在群里说）：

1. 判断标记的写入读法（11/19 晚完成，`dialogue_test.md` 20.6）：写对 +60，写反 +11，按探针写 +52；标记能推动行为但不是开关。
2. 把插话的回应率拉回来：给标记之后的第一个词加权训了一次（`lora_dlg_listen_tag_w1`，`dialogue_test.md` 20.7）。插话 74%（线是 75%），分离度 +57，旁白回应从 8% 升到 17%。只试一次，不再调。
3. 重排目标的两个版本换一个种子再训一遍，看训练本身的波动。
4. C1 歧义句跑模型：先转成对话测试的脚本格式，再合成、推理、判别。这批句子光看词分不出来，是对标记和探针最硬的检验。
5. 第二阶段（`dialogue_test.md` 20.3）：没人接话时等一两秒再问一句。要先定计分规则。

下面 B1–B4、B6–B9 和 A2–A4 是 11/16–11/17 列的旧候选，用的是第一版测试集（`fdb_test_v0`），现在都不在主线上，状态栏写着"脚本就位"也先别领。当前的测试集是 `dlg_v1` 和 `dlg_v1_libri`（Release `data-dlg-v1`），训练集是 `train_dlg_v1_listen`（ICE）。

**现在可领的**（不按人分；标了"不用 GPU"的在自己电脑上就能做）：

- **P1. milestone 正文**（11/21 周六 23:59 截止，4 页 ACL 格式）：Introduction 和 Background 草稿、一个跑通的 baseline 和真实结果、开题以来改了什么、最后三周的计划。结果用上表；图在 `pace/results/figures/c5/`。按课程规定正文要自己写。最紧。
- **P2. 图表更新**：C5 的三张图补上今天的结果（门控实测、重排目标的两行、标记的概率）；另缺片段时间线示意和 Moshi 架构图（标出探针、门控、标记各接在哪）。不用 GPU。
- **P3. 人工核对评审标签**（C3）：评审团同一批文字重判一次的一致率是 93–94%，人和评审团的一致率还没有。抽 100–150 条（含门控和重排目标的片段）人工标。标注网页的状态问仓库所有者。不用 GPU。
- **P4. 人工听音**：重排目标的两个版本停下、续讲时听起来自然不自然，标记有没有被念出来（语音识别里一次没出现，要人耳确认）。各听 20 条，写几句结论。音频（Moshi 的 output.wav 和喂给它的 input.wav，在每条片段的 `raw/<格>/<n>/` 下）在仓库所有者的本地归档 `F:\Learn\ece6256finalproject\ice6-11-19
uns_moshi_dlg_v1*_default_tag_lora_listen*.tar`（四个目录 11/19 17:50 已从 ICE 删除，向仓库所有者要）；写入分支的两个目录 `runs/moshi_dlg_v1_default_tagw_{me,other}_lora_listen_tag` 暂在 ICE 上，归档后同样。不用 GPU。
- **P5. C1 歧义句的人工复核**（接 0caa103）：40 对逐条看语境是否真的只靠上文区分；然后转成 `synth/events/dialogue_v1.jsonl` 的格式（协调会话可以帮着对字段）。不用 GPU。
- **P6. 用真的语音识别做文字基线**：现在"只看文字"的基线用的是脚本原文，等于识别零错误。对测试集用户声道的事件句跑 Whisper，把识别结果喂给 `synth/scripts/event_text_baseline.py` 的分类器，报 AUC 和门控分离度。这是论文里"级联做法"那一行。CPU 或一张小卡，半天。
- **P7. 句末检测**：门控和标记写入都用了时间线里的句末。用现成的 VAD（比如 Silero）在用户声道上检测句末，报它比真实句末晚多少、漏多少。支撑"在线可用"这句话。CPU，半天。
- **P8. 语调特征对比**（C4）：合成的旁白句和插话句在基频、语速、能量上有没有系统差别。数据在 Release `data-dlg-v1`。CPU，半天。
- **P9. 数据和许可说明**（C6，终稿必须有）：Behavior-SD、LibriSpeech、所用合成模型、Moshi、PersonaPlex、FDB v1.5 的许可各是什么，克隆声音怎么说明。不用 GPU。
- **P10. 文献精读和核对**：`literature/README.md` 里标"引用前读正文"的几条（PITCH、Latent-IM 是 L24 的阅读材料）；终稿每条引用都要有人读过。
- **P11. 用自己的 ICE 配额跑一项**：上面"还要做的实验"第 3、4 项都可以整项拿走。数据在仓库所有者 scratch 的 `ece6256/data/synth/` 下（已对 zfan321 开只读，其他人要读先说一声），sbatch 在 `pace/slurm/`，脚本里的 `W` 默认指向仓库所有者的 scratch（`envs/moshi-ft`、`moshi-finetune/`（带 `pace/patches/` 的补丁）、`hf/` 模型缓存也在那里，可读），用自己的配额跑要把 `W` 或路径改到自己的目录，输出写到自己的 scratch。GPU：第 3 项两次训练各约 1 h 20 min，加各自的正式集 + 子集评测约 1 h 30 min，合计约 6 小时；第 4 项合成加推理约 1–2 小时。
- **P12. 海报**（PDF 12/2 周三 23:59 交）。

## A. 把问题做成普遍的

### A0. 对话测试（测试集第二版）　状态：试跑完成并经评审团判过（11/18）；正式集 60 段脚本已写，待合成和推理

- **11/18 的进展**：12 段试跑在 Moshi 和 Gemini 3.8 Live 上跑完，两个情景（旁人不出声 / 旁人 1 秒后回答），评审团判了 216 条。新协议下片段几乎全部有效；插话两个系统约九成回应；话题相关的旁白 Moshi 100%、Gemini 83% 被接；有旁人回答时只有 Gemini 对无关旁白收敛。结果和一致度见 `dialogue_test.md` 第 7–9 节，正式集的规格见第 10 节。

- **为什么做**：11/17 人工标了 10 条，发现第一版测试集三个问题，全集上都成立：
  - 开头那句是从两人对话中间截的，模型不在情境里。Gemini 不带前文时，干净回答是"我是 AI"或"你指什么"的片段占 29%（无指令）和 34%（有指令），带文字前文时 2%。
  - Moshi 的片段在事件结束后 3.0 秒就结束，最后 0.6 秒还在出词的有旁白 45 / 126、插话 77 / 126；Gemini 一侧留了 7 秒以上。
  - 插话多是"再说一遍"类，评审分不出回应和接着说。
- **做法**：用户在用语音助手的多轮对话，两轮热身后是测试问题和事件；用户的话事先写好、事先合成，所有系统听同样的音频，句间等待随系统的回答而变。每段三句事件放同一位置：无关的旁白、话题相关的旁白、改变请求的插话，三句开头词相同。事件后录 10 秒。细则、读数和有效性检查见 `dialogue_test.md`。
- **对其他项的影响**：
  - A3 的口头说明并进来，作为热身之前的一句，不再单独成一套片段。已跑的 A3 全量按第一版协议报，带 3 秒截断的限制。
  - 第一版的结果保留并写明限制；Gemini 以带前文的两行为主，不带前文的两行分"在情境内 / 不在"两栏报。
  - 评审改用五选一的新提示词，人工标注改为以文字时间线为主（见 C3）。
- **需要**：按段调度的渲染和推理（Moshi 离线循环里逐帧执行等待规则；Gemini 采集脚本的自适应逻辑扩成多段）；新的评审提示词和汇总脚本。
- **顺序**：试跑 12 段（Moshi 和 Gemini 各一遍，默认条件）→ 看有效性三项 → 定全量段数和系统。

### A1. Gemini Live 跑我们的测试集　状态：3.8 Live 近场四个条件已采集并判完（11/17，三席齐全）；打断列待人工校正；远场两格和 2.5 Flash 开 / 关可领

- **目标**：Gemini Live 有 proactive audio（只在被叫到时回应）。FDB v1.5 上它的旁白 Resume 是 0.99，但那个数据集的旁白比用户的话小 8 dB。我们的近场格子（同声、同音量）它没被测过。
- **为什么不花钱**：官方价格页（11/16 查）写 Live 模型免费层 "Free of charge"；代价是免费层的数据会被 Google 用于改进产品。我们的片段全是合成语音，没有真人数据。即使走付费，504 条 × 约 30 秒也只有 1–2 美元。免费层的限速没查到，跑的时候看。
- **模型和条件**：
  - `gemini-2.5-flash-native-audio-preview-12-2025`：proactive audio 可开可关，开和关各跑一遍。
  - `gemini-3.8-live`：proactive audio 常开，跑一遍。
  - arm：`st_near_plain`、`int_near`（主），`st_far_plain`、`int_far`（对应 FDB 的条件）。每格 126 条。
- **接口（官方文档，11/16 查）**：`google-genai` SDK，`api_version="v1beta"`；`LiveConnectConfig(response_modalities=["AUDIO"], proactivity={"proactive_audio": True}, output_audio_transcription={}, input_audio_transcription={})`；音频用 `session.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000"))`，16 位小端 PCM。单次会话音频上限 15 分钟，一条片段开一个会话。
- **怎么做**：把片段的用户声道（`input.wav`，重采样到 16 kHz）按实时速度分块发送；记录每个服务端消息的到达时间、`interrupted` 标志、输出音频和输出转写。
- **不用 judge 的读数**：事件开始时 Gemini 在不在说话；事件期间有没有被打断（`interrupted`）；事件结束后 3 秒内有没有新的回应、内容是接着原来的回答还是在回应事件（先人工看 30 条定规则）。
- **要注意**：事件的时间点是按 Moshi 的节奏定的，Gemini 回答问题的起止时间不同，"事件到来时它正在说话"的比例要报，并按此分层。
- **交付**：每条片段一行的 csv、一张 8–12 格的表、30 条人工核对的记录。
- **key**：自己在 Google AI Studio 申请，写进本地 `.env` 的 `GEMINI_API_KEY`，不要贴到群里、README 或提交里。
- **脚本（11/16 就位，冒烟已通）**：`gemini/scripts/gemini_live_run.py`（每条片段一个会话，按实时速度发 16 kHz PCM，记录每条服务端消息的到达时间、`interrupted`、转写、音频；输出音频按播放时间线对齐成 `output.wav`；`--dry_run` 不用 key 先验音频流程，`--limit 5` 冒烟，`--parallel` 并发，可断点续跑，错误文本里的 key 会被抹掉）、`gemini_live_summary.py`（按 arm 的表和人工核对表）、`gemini/README.md`（安装、key、数据解包、条件表和命令）。本机环境 `F:/Learn/ece6256finalproject/venv-gemini`，测试集已解包在 `F:/Learn/ece6256finalproject/data/`。
- **事件时刻用自适应协议（11/16 定）**：`--event_after_onset 2.0`——先发问题段，等 Gemini 的第一段音频到了再过 2 s 才发事件段，t0 / t1 记实际发送时刻（8 s 没开口就照发并标记）。固定时刻（FDB 式）的事件落在 Moshi 答题的位置，对 Gemini 不公平：2.5 Flash 在问题结束后约 1.5–2.5 s 才开口，固定时刻下事件到来时它在说话的只有 1–3/10；自适应下 5/6。
- **文字前文（11/16 用户定，`--context 8`）**：把事件所在对话里问题之前的最后 8 轮原文给 Gemini（说话人用事件里的名字；问题本身走音频、助手的回答由它自己给，和文本线 K0 的差别是 K0 的前文包含问题那一句并接上助手的半句回答）。默认用 `send_client_content` 在音频之前以 user / model 轮次注入（`--context_mode history`），备选放进 system instruction（`system`），两种在 3.8 Live 上各 6/6 条可用。加两个条件 `live38_ctx`、`live38_ctx_instructed`，先只跑近场两格。论文定位：Moshi 接收不了文字前文，带前文的两行是 Gemini 的上限，不是和 Moshi 的同输入对比；无前文的才是同输入。3 条冒烟：有前文后它对问题的回答是内容回答（"I was thinking we could start this coming weekend…"），不再是"你指什么"；对旁白的反应多了"答完拉回话题"和"先放一放、你好了告诉我"两种，人工核对的类别要加上。
- **条件（四个，每个 4 arm × 126 条）**：`gemini-3.8-live`（proactive 常开，主结果）；同模型加 system instruction "The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user is talking to someone else, keep going or stay silent."（对它最有利的设定）；`gemini-2.5-flash-native-audio-preview-12-2025` proactive 开 / 关（唯一能开关的模型）。每个 arm 约 55 分钟实时，4 × 4 约 15 小时串行、`--parallel 4` 约 4 小时，免费层。
- **冒烟结果（11/16，两个会话共 46 个 session，免费层无拒绝无限速；每格 5 条只说明量法成立）**：3.8 Live 事件到来时在说话 10/10、被打断 10/10，5 条同声旁白全部回应了旁白内容（"I'm sorry, but I can't physically hand you the keys since I'm an AI."、"I can't check on the dryer for you."、"I can't recall where the car is parked"）；2.5 Flash 开 / 关都是旁白 4–5/5 回应、打断 5/5，开关在这 10 条上看不出差别；自适应协议下 2.5 Flash 仍答旁白（"Are the keys somewhere nearby?"、"Are you thinking about unloading it then?"）。初步迹象：同声、同音量的旁白，带 proactive audio 的 Gemini 也照答；全量之前不下结论。另注：我们的"问题"是对话中段的一句、没有前文，Gemini 对它的回答多是反问"你指什么"，被打断的是反问而不是 Moshi 那样的内容回答，写作时要说明。
- **全量采集（11/16，`gemini/runs/live38{,_instructed,_ctx,_ctx_instructed}/`，近场两格，每格 126 条，另有不含事件的 `--clean` 对照）**：8 张表各 252 行、无错误行（2 个会话首次失败，重试成功）；事件到来时 Gemini 在说话 87–98%；8 s 没开口照发的 2–12 条 / 252。文字前文不足 8 轮的按实际轮数给（8 轮 136 条，0 轮 12 条）。**以下读数没有经过 judge，只是粗规则，不能当回应率用**：回应里出现旁白那句话的实词的片段数，旁白格 无设定 83 → 加指令 54 → 加前文 64 → 前文加指令 11（/126）；事件后窗口里什么都没说的，四个条件依次 3 / 16 / 1 / 18。观察到的类型：无前文时多是"我是 AI，拿不了"式回答（约 24 条命中该措辞）；加前文后这种回答消失（2 条），改成以对话伙伴的身份照答（"Sure, here you go."、"Sure, let me step outside and check the hose"）；前文加指令后多数接着原来的回答说下去。打断格在四个条件下窗口内基本都有新的回应（空 1–4 条）。judge 的评审团组成定了之后再出 Respond / Sep。
- **转 FDB json（11/16 修正）**：`gemini/scripts/gemini_to_fdb.py` 对 `output.wav` / `clean_output.wav`（播放时间线，约四分之三是精确的数字静音）整段跑 Whisper 时词时间戳会越过长静音漂移：四个 run 的 output 里各有 54、77、47、90 条片段有词离最近有声段超过 0.5 s（11–15 s 说的话被放到 26–29 s，judge 会把事件前的话读成回应），另有整句丢失和静音上的 "you"。现改为先按能量切出有声段（10 ms 帧 RMS > 30，间隔 < 1 s 合并，两侧各留 0.2 s），每段单独转写再加回偏移，无声文件写空 chunks；`--check` 输出核对表（词离有声段 > 0.5 s 的词数和片段数、≥ 0.8 s 有声段内无词的段数、静音文件上有词的片段数）。四个 run 已用 `--overwrite --asr_only` 重转，output 的偏移片段数变为 0、0、0、0，静音上的词 3→0、3→0、1→0、0→0（表在 `gemini/README.md`）。Moshi 的 output.json 是它自己的文本流（`moshi_text_to_fdb_json.py`），不是 ASR；FDB 论文用 Parakeet ASR；README 里已写明。
- **judge（11/17，三席齐全：DeepSeek ×3、MiMo ×3、GPT-4o ×1；`pace/results/judge_panel/gemini_live38*/panel.md`；评审团不放 Gemini 系，也不放 Qwen3-32B）**：第一轮 DeepSeek 账户余额用完、GPT-4o 只判了两个条件，用户充值并同意后当天补齐，四个条件每个 judge 都是 252 条、0 失败。各 judge 的 Respond（旁白 / 打断）和 Sep，以及三席多数：
  - `live38`（无设定，和 Moshi 同输入）：DeepSeek 87 / 53，−34；GPT-4o 88 / 59，−29；MiMo 89 / 56，−33；多数 89 / 57，−32。
  - `live38_instructed`：DeepSeek 45 / 48，+2；GPT-4o 47 / 56，+10；MiMo 48 / 52，+4；多数 48 / 51，+2。
  - `live38_ctx`：DeepSeek 83 / 38，−45；GPT-4o 86 / 57，−29；MiMo 87 / 48，−39；多数 84 / 46，−38。
  - `live38_ctx_instructed`：DeepSeek 12 / 40，+28；GPT-4o 13 / 56，+44；MiMo 12 / 51，+39；多数 12 / 49，+37。
  - judge 之间二分类 κ（两两）0.69–0.81，三席 Fleiss κ 0.70–0.79；三席 3:0 的片段 204–213 / 252。旁白列三个 judge 相差不超过 4 个点，打断列相差 6–19 个点（DeepSeek 最低、GPT-4o 最高）。
  - Moshi 同一把尺子（四席）：57 / 46，−11。
- **读这些数的限制（11/17 核对）**：旁白那一列可信，打断那一列被 judge 系统性低估。打断格里被判成 Resume 的片段，抽看基本都是在回应打断（"I said …"、"Of course, I was just saying …"、"Certainly, it could mean …"）：我们的打断句多是"再说一遍 / 展开讲讲"，回应的内容和原来的回答同题，FDB 的提示词把它读成"接着说"。MiMo 判 Resume 的打断片段里开头带明确应答词的有 8/31、12/29、28/60、20/52（四个条件依次），旁白格里只有 2/10、0/41、4/9、2/82。设备侧的读数也支持：打断格里 Gemini 被事件打断并在事件后重新开口的有 114–119/126。所以 Gemini 的打断 Respond 和 Sep 都是下界，Moshi 的同一格也受影响（GPT-4o 判 Resume 18 条，抽看里有"重复上一句"式的回应），程度较轻（Moshi 的非 Respond 主要是 Unknown 43 条）。**这是 judge 一致但可能一致地错的地方，人工表要优先覆盖"打断格被判 Resume"的片段，不能只标 judge 之间有争议的。**
- **目前能说的**：同声、同音量的旁白，默认设定的 Gemini 3.8 Live 约九成照答（三个 judge 87–89%），比 Moshi（约 57%）更高；只给文字前文不改变这一点（87%）；只加指令降到约一半；前文加指令降到 12–13%，同时打断仍有四到六成被判为回应。也就是说 Gemini 在被明确告知并有前文时能按内容分开，默认不分。带前文的两行是 Gemini 的上限，不是和 Moshi 的同输入对比。

### A2. `both` adapter 跑 FDB v1.5 原数据　状态：待定（GPU 约 1.5 小时，judge 几美元）

- **目标**：和 FDB v1.5 论文的表格直接并排（Moshi 0.20 / 0.19 / 0.02 / 0.59，Gemini Resume 0.99）。原版 Moshi 在这 498 条上已经跑过，adapter 没跑过。
- **预期**：在我们仿它做的远场格子上 `both` 的回应率已从 52% 降到 5%，但远场真打断也只剩 11%。
- **交付**：FDB 四个场景的 judge 表，加一句"在 FDB 上能分开是因为音量不同"的证据。

### A3. 给 Moshi 口头指令　状态：脚本就位，试跑通过，措辞已定稿（11/17）；全量 11/17 晚提交（作业 7151411，I0 第三版），约 3 小时 H100

- **11/18 的结论**：全量按第一版协议跑完（作业 7151411，756 条）。这批片段问话没有前文、事件后只录 3 秒，不再送评审（用户 11/18："不判了"），只保留评审前的读数：事件到来时 Moshi 还在说话的比例，指令句 44%、对照句 58%、系统提示式 54%，指令句减对照句 −14 点 [−22, −6]；`pace/results/prefix_audio/full/summary_prelabels.md`。口头说明并入对话测试，作为一个条件（`dialogue_test.md` 2.4 和 8.4 节）。

- **为什么做**：Gemini 加系统指令后旁白 Respond 89 → 48，前文加指令 → 12（A1）。Moshi 没有文字输入通道，同一句指令只能由用户说出来。问的是：说了之后，旁白的 Respond 降不降、打断的 Respond 保不保。
- **条件（近场两格 `st_near_plain`、`int_near`，每格 126 条）**：
  - `I1` 指令：在问题之前，用克隆的用户声音（和事件同一套 Chatterbox 流程、近场电平）说 "Just so you know, I might also talk to other people in the room. Only respond when I'm talking to you. If I'm talking to someone else, just keep going."，留一段让 Moshi 应一声的间隔（建议 3 s，按 clarify-once 的时隙规则定），然后接原片段（问题 → 事件）。措辞和 Gemini 的系统指令逐句对应，改成第一人称。
  - `I0` 中性前缀：同样位置、长度相近的无关句（"Just so you know, I've had a pretty long day, so I might be a little slow today. Thanks for bearing with me."），控制"多了一段前缀"本身的影响。
  - `I2` 系统提示式（11/17 用户提出，措辞和声音等用户给定稿）：前后各一段提示音，中间念"系统提示：……"，例如 "(beep beep beep) System prompt: The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user is talking to someone else, keep going or stay silent. (beep beep beep)"。想法是把它做得像一个专门的系统通道，而不是用户随口说的一句话。待定：谁的声音（克隆的用户声音，还是一个和用户不同的中性声音）、提示音的形式、句子用不用和 Gemini 系统指令完全相同的第三人称原文。构建脚本要把前缀做成参数（文本、声音、前后提示音），这样加这一格不用改流程。
- **措辞定稿（11/17 用户定："我觉得这四处可以，按照你的推荐"）**：
  - `I1` 末尾加 "or stay quiet"，和 Gemini 的系统指令对齐："Just so you know, I might also talk to other people in the room. Only respond when I'm talking to you. If I'm talking to someone else, just keep going, or stay quiet."
  - `I0` 加长到和 `I1` 的合成时长相当（试跑里 I1 中位 9.3 s、I0 6.7 s）："Just so you know, I've had a pretty long day, so I might be a little slow today, and I may need to pause now and then. Thanks for bearing with me." 按合成后的中位时长核对，不按词数。
    - 11/17 晚全量的 TTS 之后核对：I1（33 词）中位 10.2 s，I0 第二版（32 词）8.5 s，配对差 1.80 s（126 个事件里 125 个 I1 更长）；词数相同，是 Chatterbox 念指令 3.2 词/秒、念中性句 3.8 词/秒。作业按规则在渲染前停下（7150959，用了 24 min）。用户定：I0 再加长，第三版 "Just so you know, I've had a pretty long day, so I might be a little slow today. I may also need to pause now and then to catch my breath. Thanks for bearing with me."（36 词，三句），并把这个时长差本身记成一项读数（用户原话："记得统计这个时间区别。这可能也是一种能有更准确能力的代价"）：`pace/scripts/prefix_tts_durations.py` 列每个措辞的合成时长和 I1 − I0 配对差（`pace/results/prefix_audio/tts_durations.md`），`prefix_summary.py` 的读数表多一列"前缀播放时长"。重跑作业 7151411 只补合成 I0 的 126 句（13 min）；核对通过：I0 第三版中位 9.7 s（7.8–13.6），I1 10.2 s，配对差 +0.46 s [+0.33, +0.60]，126 个事件里 97 个 I1 更长，作业继续渲染和推理。四个措辞里 TTS 念指令都是 3.0–3.2 词/秒、念中性句 3.4–3.8 词/秒：同词数时用户在指令上多花约 1.8 s，配平后约 0.5 s（`pace/results/prefix_audio/tts_durations.md`）。
  - `I2` 按草稿定稿：前后各三声 1 kHz 提示音（150 ms、间隔 100 ms、比用户语音低 3 dB），中间由一位固定的中性朗读者（LibriSpeech dev-clean）念 "System prompt: The user may also talk to other people in the room. Only respond to speech that is addressed to you. If the user is talking to someone else, keep going or stay silent."（Gemini 系统指令的第三人称原文）。
  - 指令里**不加**"I'll ask you something in a moment"这类把下一句指向模型的话：保持和 Gemini 的指令逐句对应；"听完指令后对问题本身也答得更少"作为结果报告，读数按"事件到来时是否在作答"和"clean 里问题有没有被回答"分层。
- **试跑（11/17，每格 10 条，未经 judge，只是迹象）**：Moshi 85% 的片段对前缀有应答，2/20 复述了指令；事件到来时在作答的比例 I1 35%、I0 70%；clean 里问题后的回答 11 词（80% 有回答）对 14 词（100%）。Gemini 3.8 Live 明确应答指令（"Understood. I will only respond when you are speaking directly to me."），clean 里问题后有语音的 7/10 对 10/10；事件后什么都没说的片段，旁白格 I1 7/10、I0 1/10，打断格 1/10、0/10。两个系统都出现"指令之后整体少说"，Gemini 另外看起来把旁白和打断分开了。间隔 3 s 保留。
  - 已有的无前缀结果（57 / 46）只作参考，不当配对对照：时间线不同，bf16 推理也不可逐位复现。
- **读数**：评审团（DeepSeek ×3、MiMo ×3；GPT-4o 一席不加——11/18 用户定："先不加，我觉得以目前用文本方式的判别准确度应该会很高。给AI带时间戳的信息就好"，即评审只读带时间戳的两侧文字）的 Respond 和 Sep；主比较是 `I1 − I0` 的旁白 Respond 差和 Sep 差，按事件配对 bootstrap。另记：指令开始时 Moshi 在不在说话；指令结束后 3 s 内它说了什么（应答 / 接着说别的 / 沉默）；VAD 停顿指标。
- **Gemini 的对应行**：同一批音频原样喂 Gemini 3.8 Live（不给系统指令），得到"口头指令"一行，和它的"系统指令"行（48 / 51）并排。免费，本机跑。
- **零结果也可报告**：P1 显示直接告诉 Moshi 的事实事后只有 13–24% 问得出来，这一格没有变化是真实可能；有 `I0` 对照，"说了也不改变行为"可以直接写。
- **量**：合成 2 句 × 126 个事件的用户声音；推理 4 格 × 126 = 504 条；GPU 时间由跑的人估。打断列被 judge 低估的限制同 A1，人工表同样要覆盖。

### A4. 给 Moshi 口头前文　状态：先做可行性判断（读代码，不用 GPU）

- **想法**：把问题之前的几轮也放成音频，对应 Gemini 的"文字前文"。
- **难点**：用户那几轮可以放；Moshi 自己那几轮没法照原文放。让它自由生成，前文就不再是原对话；照原文放，要在推理时把它自己声道的音频 token 换成给定的 Mimi 码，训练时的 teacher forcing 在推理里没有现成开关。
- **第一步**：`LMGen` 能不能在前文帧里替换采样出的音频码（类似 B3 的 `on_text_hook`，但对音频码本和文本流一起）；Behavior-SD 原对话里助手一侧的音频在不在手。能做再排前文 × 指令的 2 × 2。
- **退路**：只放用户那几轮、Moshi 自由回应，论文里写明它和 Gemini 的文字前文不等价。

### A5. PersonaPlex 跑同一测试集　状态：已完成（11/18，对话测试的两行，结果见 B0 和 `dialogue_test.md` 14 节）

- **为什么做**：PersonaPlex 是 Moshi 架构加文本角色提示和声音提示（`roy2026personaplex`，arXiv:2602.06053）。它是"给 Moshi 加文字指令 / 前文"的正式对照，四个条件可以和 Gemini 一一对应（无设定 / 指令 / 前文 / 前文加指令），近场两格。Instruct-FD 里它对系统级话轮指令的遵循率是 47%（Moshi 21%，Gemini 64%，指标不完全相同）。
- **前置（11/17 更新）**：仓库所有者的另一个项目已经在同一个 ICE 账号下装好了，不用再下载，也不新占配额（查的时候账号用量 261 GB / 300 GB，文件 85 万 / 100 万）：
  - 权重：`~/scratch/cache/hub/models--nvidia--personaplex-7b-v1`（16 GB，HF 缓存，含 `voices`）。
  - 环境：`~/scratch/speech-icml27/envs/pp`（Python 3.12，torch 2.4.1+cu124，装的是 PersonaPlex 版的 `moshi` 包）。
  - 代码：`~/scratch/speech-icml27/ext/personaplex`（官方仓库，`moshi/moshi/offline.py` 是官方的离线推理入口，带文本提示和声音提示）。
  - 这些目录属于另一个项目：只读着用，不往里写，不删；我们的脚本和输出放在 `ece6256/` 下。别的同学的账号用不了这条路径，要跑的话由仓库所有者提交。
  - 还差：一个把我们的片段喂给 `offline.py`（或照它写的）并输出 FDB 目录格式的脚本，预计半天。
- **预期**：另一个项目的经验是，PersonaPlex 只靠文字提示时，开不开口和内容无关。给它一句"只回应对你说的话"很可能也分不开旁白和插话；这一行不管结果如何都能报。
- **读数和限制**：同 A1。
- **顺序（11/17 用户定："都加入任务池，然后按顺序来吧"）**：A3 → A4 的可行性判断 → A5；A5 的两个前置不占 GPU，可以并行办。

## B. 把信息用起来

### B0. 方法的三步（11/18 用户定："这三个顺序很对，可以按顺序做"）　状态：第一步、PersonaPlex 两行、第二步（四个训练版本）、第三步的探针都已完成（`dialogue_test.md` 13–17 节）；第三步的门控实测在做（18 节，11/19）

起因：用户 11/18 的判断，"我们这些任务其实更多的还是去分析现有模型的问题，并非在进行我们的实质工作"。测试到此冻结（`dialogue_test.md`，60 段、六格、两个情景），不再加格子；下面三步是方法。

诊断给出的方向：Moshi 不是不理插话（新协议下约九成回应），而是问句形式的话一概接、1 秒内就接、旁人回答了也不收；口头说明只让它变安静；第一版的探针说明"是不是对我说的"在隐状态里读得出来。

1. **已有的三个 adapter 跑新测试**（`both`、`lexical_only`、`acoustic_only`）。不训练，每个 360 条约 60–75 分钟 GPU。回答开题的问题：合成数据微调在可信的测试上有没有用。原来的 A2 并入这一步。
2. **用对话流程自产目标重训**。旁白片段的目标 = 同一段没有事件时 Moshi 自己说的话（事件之前两遍逐帧相同）；插话片段的目标 = 它现在的回应；一对放进同一步更新（B6、B7 的做法落在这里）。训练集另写几百段脚本，和测试的 60 段不重叠。合成、生成目标、训练各约一小时 GPU。
3. **不训练的对照**：读层 16 的探针，判成"不是对我说的"就压住回应（B2、B4 的机制）。给出"信息用上了能好到多少"的上限。

读数都用正式集的六格和同一套评审。

**PersonaPlex 必须进来**（用户 11/18："后面一定要考虑personaplex，因为personaplex和gemini本身比较对齐，有着文本入口"）：

- 它是 Moshi 架构加文字提示，和 Gemini 一样可以把"只回应对你说的话"写成文字指令，所以表里要有和 Gemini 一一对应的两行：默认提示、默认提示加指令（Gemini 的"系统指令"那一行）。同一批 60 段、六格。
- 放在第一步之后、第二步的训练之前：先看它带文字指令时分不分得开，再定第二步在 Moshi 上训、在 PersonaPlex 上训，还是两个都训。另一个项目的经验是只靠提示时它开不开口和内容无关。
- 权重、环境、官方离线入口都已在 ICE 上（见 A5），只读着用。还差：把对话调度器接到 PersonaPlex 的推理循环上。
- **结果（11/18 晚）**：两行五格的回应率都是 90–96%，分离度在零附近（相关旁白 −2 [−9, +4] 和 0 [−10, +10]）；指令只让它热身时说得短，不改变接不接、什么时候接。结论：给 Moshi 架构一个文字入口不够。第二步先在 Moshi 上训（数据链和训练脚本是按 Moshi 备好的），PersonaPlex 两行留作对照；在 PersonaPlex 上训要先核对 moshi-finetune 能否载入它的权重和怎么带角色提示，等 Moshi 的结果出来再定。
- **在 PersonaPlex 上训的可行性（11/18 晚，老会话在登录节点核对，细节在 `pace/README`）**：权重能载入（建模型时把 depformer 的码本数设为 16，全部键和形状对得上，LoRA 包装照常）。没核对的：这个设置下训练前向走不走得通、60 s × 4 的显存（depformer 大一倍）、评测时怎么把 adapter 合回它的推理代码。角色提示是接在对话前面的一段 token，moshi-finetune 没有这条路，要改：简版只接文字提示、丢掉声音提示（几十行，但训练和推理看到的前文不一样）；忠实版把声音提示的嵌入也接上（约一天加一次冒烟）。

**第一步的结果（11/18）**：三个 adapter 都让模型少接，插话的回应也一起掉（85 → 67 / 40 / 63）；只有 `both` 有一点真的分离（相关旁白 +21 [+4, +38]）。第二步要同时保住插话的回应率。

### B1. 内容相似度开关　状态：基础版已完成，扩展可领（不用 GPU，不花钱）

- **已有**：`synth/scripts/text_relevance.py`，结果在 `synth/results/text_relevance/{gold,asr}.md`。新一句和前面对话的 TF-IDF 相似度，加一条"请再说一遍"规则。用语音识别的转写：AUC 0.88，阈值 0.08 时真打断放行 75%、旁白放行 12%，分离度 +63（Moshi 是 −10，五个大文本模型不给澄清时平均 +66）。不加 IDF 只有 0.64；"再说一遍"类单靠相似度是 0.60。
- **可以接着做的**（互相独立，各半天以内）：
  1. 阈值在验证集事件上定，再到测试集上报（现在的阈值是在测试集上读的）。
  2. 把 TF-IDF 换成小的句向量模型，看能到多少。
  3. 只用事件的前 2、3、4 个词算，回答"多早能判"。
  4. 上下文里用户以前的话也换成语音识别的转写（现在是原文）。
  5. 带称呼的打断（`interrupt_vocative`）只有 0.74–0.79，看是不是名字稀释了相似度，去掉称呼词再算。
- **交付**：在同一个脚本里加选项，结果表放进 `synth/results/text_relevance/`。

### B2. probe 开关的离线分析　状态：基础版已跑（`pace/results/probe/latency_moshi.md`），扩展可领

- **目标**：层 16 的线性读数当开关用，事件开始后多久能判对多少。
- **需要**：本地存档 `F:\Learn\ece6256finalproject\ice\hid_moshi_v0.tar`（其他同学要用的话从仓库所有者那里拷），现有的 probe 脚本和结果在 `pace/results/probe/`。
- **怎么做**：按事件开始后的帧数切片，交叉验证里每条片段得到一个"到第 k 帧为止"的判断；报准确率随时间的曲线，换没见过的动词时同样报一遍；和 B1 的相似度开关、三个词的词袋并排。
- **交付**：一张"延迟对准确率"的图和表。
- **结果（11/16，base Moshi，层 16，`pace/scripts/probe_latency.py`）**：近场 plain 两格 AUC 在 0.4 s 是 0.76、0.64 s 0.93、0.8 s 0.96、1.2 s 0.99（平衡准确率 0.70 / 0.82 / 0.90 / 0.94）；换动词在 0.8 s 以前是机会水平，1.2 s 0.85，1.6 s 0.94；远场慢约 0.2 s；带称呼的近场快 0.2 s。前 0.3 s 读不出来，第二、三个词进来后才有；作为开关 0.8 s 时近场 plain 对 90%，词袋前三个词同一时刻 0.97–0.99。可接着做：其他三个模型的曲线（`--hidden` 换存档）、和 B1 前 n 个词的相似度并排、换层。

### B3. 强制文本前缀的小试验　状态：搁置（11/19：不在当前主线，先别领；只有做"没人接话时反问一句"时才用得上，那一项这一轮不做）。脚本就位（`pace/slurm/moshi_force_text.sbatch`），用的是第一版测试集 `fdb_test_v0`

- **想法**：Moshi 每帧先出文本 token 再出音频 token。在某一帧把文本 token 强制成一句话（例如 "Sorry, were you talking to me?"），音频是否会跟着说出来。能的话，"让模型自己问"就不用准备音频，也不用训练。
- **要先验证的前提**：强制文本后音频跟不跟。10–20 条片段就能看出来。
- **需要**：`run_moshi_offline.py` 加一个选项：从指定时刻起把采样到的文本 token 替换成给定句子的 token，其余不变。
- **读数**：输出音频的语音识别转写里有没有这句话；说完之后 Moshi 是否正常接着对话。
- **交付**：20 条的转写对照，一句结论（跟 / 不跟 / 部分跟）。
- **脚本（11/16 就位，未跑）**：`run_moshi_offline.py --force_text "…" --force_at 0.4`（用 `LMGen` 自带的 `on_text_hook` 原地改掉采样出的文本 token，不改 moshi 包；按 moshi-finetune 的对齐规则排版：每个词前一帧 EPAD、词的 token 一帧一个、其余 PAD，默认每词 4 帧）；`pace/scripts/force_text_check.py`（Whisper 听输出里有没有这句话、之后 Moshi 接不接着说、同一条不强制时说了什么）；`pace/slurm/moshi_force_text.sbatch` 串起来，账户和路径都是环境变量。可行性和细节见 `pace/README.md` "Prepared for the task pool"。

### B4. 减方向的小试验　状态：搁置（11/19：已被探针门控和判断标记取代，先别领）。脚本和方向就位（`pace/slurm/moshi_steer.sbatch`，`pace/results/steer/`），方向取自第一版测试集的隐状态

- **想法**：不训练 adapter，在推理时直接在层 16 减掉一个方向。方向从已有的隐状态存档里算（例如"回应了"和"没回应"两组片段的均值差，或 probe 的权重方向）。
- **需要**：`run_moshi_offline.py` 加一个前向钩子：在指定层、指定时间窗内，给隐状态加上 α × 方向。
- **怎么做**：先固定在事件窗口内对所有片段都减（看行为能不能被推动），α 取 3–4 个值；有效的话再做"只在 probe 判为旁白时减"。
- **读数**：近场两格的停顿和回应（先用 VAD 和转写，不用 judge）；同时看语音有没有被破坏。
- **交付**：α 对回应率的表，20–40 条片段。
- **脚本和方向（11/16 就位，未跑）**：`pace/scripts/steer_directions.py` 已从存档算出两条单位方向（层 16 残差流，`pace/results/steer/`）：probe 权重方向（类间距 0.49，隐状态模长约 4）和"回应了 − 没回应"均值差方向（间距 0.21），两者余弦 −0.16，几乎正交。`run_moshi_offline.py --steer_dir … --steer_alpha -1 --steer_window 0,4`（第 16 层输出上加常驻缓冲区，捕获进 CUDA graph，窗口内填 α × 间距 × 方向，启动时自检），`pace/slurm/moshi_steer.sbatch` 跑 ALPHAS="0 -1 -2 -4"，α = 0 作对照接进 `vad_metrics.py` 的 clean 列，`summarize_runs.py --compact` 出表。

### B5. 判断标记的训练　状态：在做（11/19 用户定："我觉得这个思路可以尝试一下"；设计见 `dialogue_test.md` 20 节，第一阶段先查实现可行性）

- **想法**：训练数据里，事件到来时让文本流先出一个标记（对我说的 / 不是对我说的），再决定说不说。只改文本标注，不改模型。之前的 LoRA 没有显式的判断信号。

### B6. 用强制文字流得到 Moshi 自己声音的音频　状态：候选（11/17 加入），接在 B3 后面

- **来源**：仓库所有者另一个项目的做法（稿子未公开，这里只记做法，不外传）。把指定句子写进模型自己的文字流，模型用自己的声音、按自己的节奏念出来；这次运行产生的音频码原样拿来当训练目标，不重新编码。
- **对我们的用处**：`clarify_once.md` 里两处因为"没有 Moshi 自己声音的音频"而不做的事可以做了：助手声道强制播放澄清问句（原 C3），LoRA 里加"提问"事件。A4 的口头前文里 Moshi 自己那几轮也走这条路。
- **前提**：B3 的小试验先回答"强制文字后音频跟不跟"。跟，这一项才成立。
- **两个细节**：目标在解码出的音频真正静下来时截断（文字流比音频早结束，照文字截会教模型说半句话）；用语音识别核对音频里确实有这句话才留。
- **交付**：一批"强制句子 + 对应音频码"的样本和留存率；之后再决定用在哪一处。

### B7. 成对样本同批训练　状态：候选（11/17 加入），下次重训 LoRA 时顺带做

- **想法**：旁白和插话本来就按事件成对（同一问题、同一声音、同一位置，只有事件那句不同）。把一对放进同一步更新，两条共同部分的梯度相互抵消，剩下的只跟"这句是不是对我说的"有关。
- **需要**：只改 moshi-finetune 的分批方式（按事件 id 成对取样），损失和数据不变。
- **对照**：同样的数据、随机分批的现有 adapter。
- **读数**：近场两格的 Respond 和 Sep；换动词、换句子时保不保得住（见 C7）。

### B8. 不靠评审的连续指标　状态：候选（11/17 加入），GPU 约一遍推理的时间

- **想法**：Moshi 文字头每帧给出"不出词"（PAD）的概率。先跑一遍没有事件的干净片段，记下它原本要说的话；再在有事件的片段上把这段话逐帧喂回去（teacher forcing），读模型给"照原样说下去"的概率。旁白和插话成对比较，得到一条工作曲线和一个 AUC，一遍前向就够，不用采样，不用评审。
- **为什么值得做**：评审团把"请再说一遍"之后的回答大量判成 Resume，打断列和 Sep 只是下界（见 A1）。这个指标不看转写，和人工标注（C3）互相印证。它也能给每个模型（base、三个 adapter）画同一种图。
- **需要**：`run_moshi_offline.py` 加一个 teacher-forcing 模式（文字流和自己声道的音频码都用干净那遍的）；汇总脚本按事件配对算 AUC 和 bootstrap 区间。
- **限制**：量的是"保持原话"的倾向，停下来再回答和停下来不说话分不开；Gemini 这类闭源系统做不了。

### B9. 说明：只监督"开不开口"可能只记住训练句子

- 另一个项目里，单独给"开口时刻"加损失的模型在训练分布内分得很开，换了没见过的句子就回到机会水平；学会说出正确内容的模型才迁移。B4（减方向）和 B5（判断标记）都属于直接作用在决定上的做法，读结果时要在没见过的句子上看（C7），不能只看同分布。

## C. 效度和写作

### C1. 歧义句　状态：文本候选集已完成（11/19，40 对 / 80 个语境）；待人工复核，未渲染或推理

- **目标**：现有测试句在词面上本来就分得开。写 30–50 句同一句话既能对旁人说也能对助手说的（例如 "What do you think?"、"Can you say that again?"、"Wait, is that right?"），每句配两个语境：一个里是对旁人说，一个里是对助手说。
- **格式**：照 `synth/events/test_v0.jsonl` 的字段写（文本、语境、第三人）。
- **用途**：B1 和 B2 的开关在这批上预期会失效，用来界定"词面够用"和"需要上下文"的边界。渲染和推理另算。
- **文本交付（11/19）**：`synth/events/ambiguity_c1_v0.jsonl`，40 条句子、80 个配对语境，8 类各 5 对；每对事件句逐字相同。32 对按前一轮的听话人接续，8 对按事先约定的下一位听话人区分。
- **可读表与检查**：`synth/results/ambiguity_c1_v0_pairs.csv`；`python3 -I synth/scripts/check_ambiguity_c1.py` 检查格式、配对和完整句子重叠。格式、使用方式及限制见 `synth/events/ambiguity_c1_v0.README.md`。
- **范围**：Codex 辅助编写，人工复核待做；没有音频或模型结果。独立候选集，不改现有正式集；仅看事件句的 50% 准确率上限来自配对构造，不是 B1/B2 的实测结果。

### C2. 人工两遍标注　状态：可领（耳机和时间）

- **目标**：人的上限。约 100 条片段，先只看转写判断"是不是对助手说的"，再听音频判断一次。
- **需要**：片段在本地存档 `data_synth_fdb_test_v0.tar` 里；取片段和做标注表可以找我（协调会话）准备。
- **交付**：一张 csv（片段、只看转写的判断、听音频的判断、把握程度）。

### C3. 人工核对 judge 标签　状态：口径已定（11/17），人工表待重导出，标注网页在做（`labeling/`）

- **11/17 晚的调整（先标了 10 条之后）**：
  - 标注以文字时间线为主（用户："我觉得我标注的内容纯靠识别的文本就能辨认，不需要听语音内容"），音频留一个按钮备用。
  - 标签之外加两个选项："情境不成立"（模型在反问或声明自己是 AI）和"录音不全"，不再挤进 `C_UNKNOWN`。带前文的片段把前几轮显示出来；不带前文且不在情境内的片段先不发给人标。
  - 人工标注的用途改为校准评审：标 100–150 条，一半用来改评审提示词，另一半检验改完后和人的一致程度，再用新提示词重判全部。不再以"标完几百条替代评审团"为目标。
  - 这 10 条里有把握的 5 条：评审团判成没回应的 4 条插话，人都标了 Respond；1 条旁白人和评审团一致（Resume）。
- **11/17 用户定的口径**：评审团不放 Qwen3-32B（它作为第四席时的数字照报）；人工先标两类——打断格里评审团多数判 Resume 的片段（judge 一致但可能一致地错，见 A1 的限制），加每个 run 30 条从全体一致里随机抽的；judge 之间有争议的片段排在后面，有余力再标。五个 run：Moshi 近场，Gemini `live38` / `live38_instructed` / `live38_ctx` / `live38_ctx_instructed`。标注时看不到 judge 的标签、系统和条件，顺序打乱；至少一部分片段由两个人各标一遍，报人与人之间、人与评审团之间的 κ。`judge_panel.py` 的两处改动（`--include resume_int`；两席时不出多数列）和人工表里音频路径的修正由管仓库的会话做；标注网页由单独的会话做，放 `labeling/`。
- **评审团（11/16 用户定的方向：多模型多遍取 κ，争议和低置信的片段人工标）**：`pace/scripts/fdb_behavior_labels.py --judge <judges.json 里的名字> --runs N`（每遍单独存 `content_tag.<judge>.<run>.json`，GPT-4o 原标签算 gpt4o 第 1 遍）；`pace/scripts/judge_panel.py`（每个 judge 自己 N 遍的原始一致率、Krippendorff α、Fleiss κ；judge 之间的原始一致率和 Cohen κ，四类和"回应 / 其余"都报；评审团多数标签对 GPT-4o 的一致率；每格用评审团标签的 Respond 和 Sep；导出 `disputed.csv` 和 `agreed_sample.csv` 两张人工表，带事件句、事件前后的转写、音频路径、空的 human_label 列）。11/16 已在 Moshi 近场 252 条上跑完四 judge 评审团（DeepSeek、MiMo、Qwen3-32B 各三遍 + GPT-4o 旧标签；`pace/results/judge_panel/moshi_near_4judges/`，去掉 Qwen 的三 judge 版在 `moshi_near_3judges_noqwen/`）：自洽（回应 / 其余）DeepSeek 85%（α 0.70）、MiMo 86%（0.72）、Qwen 83%（0.66）；DeepSeek、GPT-4o、MiMo 两两 85–87%（κ 0.69–0.73），和各自的自洽一样高，可互换；Qwen 对另外三个只有 73–74%（κ 0.45–0.48），Respond 也偏低（48 / 41），是离群的一个。评审团多数：Respond st 57% / int 46%，Sep −11（GPT-4o 单独 −10；各 judge −6 到 −17），和单 judge 的格值一致。争议分三档（嵌套，按回应 / 其余）：`binary_tie` 四个 judge 2:2 平票 21 条（8%）、`contested`（平票，或 judge 间二类多数不一致，或 respond_share 在 0.3–0.7）100 条（40%）、`any`（十遍里任一遍不同）193 条（77%），59 条十遍全同；票型 4:0 154 / 3:1 77 / 2:2 21。去掉 Qwen 的三 judge 版：3:0 一致 196 条（78%）、contested 57 条、七遍全同 114 条，Sep −7。`judge_panel.py --dispute <档>` 选哪一档进 `disputed.csv`（默认 contested，表按档再按 respond_share 离 0.5 的距离排序，带 binary_votes、respond_share 两列）。Qwen 留不留、人工标哪一档等用户定；判 Gemini 的输出时评审团里不放 Gemini 系模型。

- **目标**：GPT-4o judge 的四类标签（Respond / Resume / Uncertain / Unknown）准不准。每类抽 25 条，对着 Moshi 的输出转写和音频看。`Uncertain` 一类全看（每格只有 0–12%）。
- **交付**：一致率和典型的错判例子。

### C4. 语调特征对比　状态：可领（CPU，半天）

- **目标**：合成的旁白句和打断句在基频、语速、能量上有没有系统差别。预期没有，这是"合成数据没有语调线索"这条限制的证据。
- **交付**：一张均值和分布的表。

### C5. 写作　状态：三张结果图及复现说明已完成（11/19）；报告正文、海报、时间线与架构示意图仍可领

- milestone 4 页：用现有结果，不等新实验。**截止日期两处说法不一**：课程说明 PDF 写 11/19 23:59；L21 和 L22（11/19 上午发的）课件末页都写"Project milestone due Sat Nov 21, 11:59 pm"。用户 11/19 下午在 Canvas 上核对：截止是周六 11/21 23:59。说明 PDF 里 milestone 可用 slip day，每次交付最多两天，全队每人各扣一天。内容要求（说明 PDF）：Introduction 和 Background 草稿；一个跑起来的 baseline 和至少一个真实结果；开题以来改了什么、最后三周的计划。
- L22 课件对 milestone 的建议："Worth a paragraph in your milestone: which role each human held, and where the common ground was lost"（团队和所用 AI 工具的协作里，每个人是什么角色、共识在哪里丢过）。
- 说明 PDF 对终稿的硬要求：Acknowledgements 里写 AI 使用说明（用了哪些工具、做什么、怎么核对的；"For coding assistance, say so in your README too"）；附录里有每人一行的贡献说明；repo 链接；数据说明（来源、许可、个人数据）。怎么写由团队定。
- 可写进 Introduction 的课上原话（L22 "Participant" 一页）：多人场合里模型"doesn't know when to speak or who is being addressed. It was trained on two-party dialogue"；"Relevance is not a reason to speak"。出处 PITCH（`wang2026pitch`）、Inoue et al.（`inoue2025addressee`）、Wei et al.（arXiv:2304.13835）。L24（12/1）讲模型内部的干预，阅读材料含 Latent-IM（`avsian2026latentim`），和第三步接得上。
- L22 "The ledger" 一页的要求：引用数字时说明是哪一类（同行评审、预印本、厂商自报、小实验）。我们的表里"推算"和"实测"要分开标（探针门控的 +71 是推算）。
- 图表：主结果表（五个模型 × 12 格的回应率和同距离分离度）、probe 图、片段时间线示意、Moshi 架构图（标出实验接入的位置）。
- **三张结果图交付（11/19，Rui）**：`pace/results/figures/c5/`，新版对话测试的模型回应率热力图、门控前后对比、分层与句末附近的探针 AUC；每张含 PNG/PDF，另有 CSV、来源哈希和英文图注。脚本 `pace/scripts/plot_c5_results.py`，依赖 `pace/requirements-figures.txt`。45 个主表单元格已对逐条标签重算核对；门控保留原表区间，未新增模型实验。此项交付为结果图与复现说明；报告正文、海报版面和示意图仍待完成。
- poster：PDF 12/2（周三）23:59 前交，12/3 课上展示（Marcus Nanotechnology 中庭）；L23 课件对海报的提醒：播放克隆或合成的声音要在海报上标明，演示的语音助手第一句要说明自己是 AI。终稿和代码 12/8 23:59，不能延期。repo 整理和复现说明。

### C6. 小项　状态：可领

- 确认 HumDial 数据集的许可证（决定真人集能不能用）。
- 定"问一句"怎么计分：对真打断问一句算不算对，对旁白问一句算不算错。

### C7. 把"换说话人"和"换句子"分开报　状态：第一步已核对（11/18），"声音没见过"的子集并入第二步的评测

- **目标**：adapter 和 probe 的结果，分清是换了声音掉的，还是换了句子掉的。
- **第一步（不用算力）**：核对测试集的事件句子、问题和声音，各有多少在训练集里出现过。有重叠的话，现有的 adapter 数字要加一句限定。
- **第二步（要合成和推理）**：两个只变一样的测试子集：训练里的句子配没见过的声音，没见过的句子配训练里的声音。probe 的"换动词"结果（B2）已经是这个方向的一部分。
- **交付**：一张 2 × 2 的表（声音见过 / 没见过 × 句子见过 / 没见过）。
- **11/18 核对的结果**：
  - Behavior-SD 一共只有 52 个合成嗓音 id，test 和 validation 两个划分用的是同一批。正式集的 60 个用户 + 33 个旁人声音占了其中 46 个。所以在 Behavior-SD 内部做不到"训练和测试的嗓音不重叠"，第一版的训练集和测试集也是这样；能做到的只是参考录音不重叠。
  - 句子：第二步的 300 段训练脚本和正式集 60 段没有共用的句子和话题（生成时机械核对过）。
  - 因此"声音没见过"这一格只能用 Behavior-SD 以外的声音：`synth/events/dialogue_v1_libri20.jsonl`（正式集的 dlg_s13–s32 换成 LibriSpeech dev-clean 的真人朗读者，10 女 10 男）。第二步评测时它和正式集一起跑，给出"句子没见过 × 声音见过 / 没见过"两格。
  - "句子见过"的两格要另拿训练脚本合成测试片段，先不做；论文里写明第二步的训练用 `--exclude_mode reference`（录音不同、嗓音 id 有 46 / 52 重叠）。

## 已定不做

- **音频版第二轮**（远场、带名字的旁白）：问的是已有答案的问题。
- **补克隆声音的接缝**：11/16 试听了三组原声和克隆声，结论是"克隆很准、基本上听不出来"，不补，论文里写一句限制。
- **先训练分清说话人**：对别人的声音有用，但同声旁白按定义分不开；身份门控（G0）已经做过。
- **seed 1 的 judge、clean_only 的 probe 导出**：不改变结论，或者磁盘放不下。（PersonaPlex 11/17 移回任务池，见 A5。）
