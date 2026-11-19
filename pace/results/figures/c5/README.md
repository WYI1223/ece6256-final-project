# C5：结果图与复现说明

这次交付对应任务池 C5 中的结果可视化：三张图、可复现的绘图脚本、绘图数据和数据核对记录。
图中数字全部来自仓库现有实验，没有重新生成标签、训练模型或新增实验。
图表由 Codex 辅助编写的脚本生成，内容和排版已检查。
milestone 正文、海报版面、终稿，以及片段时间线和架构示意图不属于这次三张结果图的交付。

## 交付文件

| 图 | PNG | PDF | 绘图数据 |
|---|---|---|---|
| 模型回应率热力图 | [01_model_responses.png](01_model_responses.png) | [01_model_responses.pdf](01_model_responses.pdf) | [model_responses.csv](model_responses.csv) |
| 门控前后对比 | [02_gate_comparison.png](02_gate_comparison.png) | [02_gate_comparison.pdf](02_gate_comparison.pdf) | [gate_results.csv](gate_results.csv) |
| 模型内部探针结果 | [03_probe_auc.png](03_probe_auc.png) | [03_probe_auc.pdf](03_probe_auc.pdf) | [probe_auc.csv](probe_auc.csv) |

PNG 为 240 DPI，适合预览；PDF 为带嵌入字体的矢量图，适合放进报告或海报。
图例、有效样本数、指标方向和主要限制均已标注。
[manifest.json](manifest.json) 记录输入文件的 SHA-256、输入版本、运行库版本以及检查条数。

## 一条命令重建

以下命令在仓库根目录运行，使用已验证的 Python 3.11。Windows 可将 `python3.11` 换成 `py -3.11`，并按自己的环境使用对应的虚拟环境激活方式。

```bash
python3.11 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r pace/requirements-figures.txt
python -I pace/scripts/plot_c5_results.py
```

已有依赖时，只需最后一条命令。不需要 GPU、模型权重、音频、语音识别工具或 API key。
默认覆盖本目录中的三张 PNG、三张 PDF、三份 CSV 和 manifest，保留这份 README。
另存到其他目录：

```bash
python -I pace/scripts/plot_c5_results.py --out /tmp/ece6256-c5-figures
```

脚本使用无界面的 Matplotlib Agg 后端，字体缓存位于系统临时目录。
这是**结果图的复现**；它不验证整个数据合成、模型训练和推理流程。

## 图 1：模型是否接管了事件句

![模型回应率热力图](01_model_responses.png)

主表来源：`pace/results/dialogue/v1/labels/main_table.md`。
脚本还读取各条件的 `behavior.*.csv` 和对应的 `clip_checks.csv`，从逐条评审标签独立重算 45 个单元格。
每条有效片段的分数是两个评审对 `RESPOND` 的均值（0、0.5 或 1），再对同一事件格的片段取均值。
取整后必须与已报告的比例一致，有效片段数必须完全一致；不一致就停止生成。

图的第一列是真正对助手说的插话，回应率越高越符合目标；其余四列是旁白，回应率越低越符合目标。
“我是 AI，做不到”这样的拒绝仍算回应了事件，不能当成忽略旁白。
不同系统和条件的有效子集不完全相同；图中没有跨系统显著性检验。
Gemini Thinking 的回答开始到事件的间隔为 0.5 秒，其余为 1.0 秒，原协议差异保留。

可用于报告的英文图注：

> Response to addressed and third-party speech on the 60-script dialogue test. Cells show the mean binary RESPOND label from two judges over valid clips; n is the number of valid clips. Higher response is desired for genuine interruptions and lower response for side-talk. Refusals count as responses. Valid subsets differ across conditions. The answer-to-event hold is 0.5 s for Gemini Thinking and 1.0 s otherwise.

## 图 2：门控是否把读出的信息用在了行为上

![门控对比](02_gate_comparison.png)

来源：`pace/results/dialogue/gate_v1/full/gate_table_online.md` 和 `gate_table_ideal.md`。
图左只展示在线回放中“真插话”和“相关旁白”两列，便于直观看见收益与代价；图右使用全部四格旁白的分离度。
分离度定义为“真插话回应率 − 四格旁白回应率的平均”，单位为百分点。
两种模式均为已判过分支 B 的**实测表**，不使用 `gate_extrapolated.md` 的推算结果。
图中保留原表的取整数字和 95% 按脚本配对 bootstrap 区间，没有根据取整数字重新计算区间。

主图使用事先设定的探针阈值 0；事后查看的阈值 −2 仍导出到 CSV，但不混入主图。
`Oracle` 使用真实标签，只是参考上限；`Words only` 使用脚本的准确文字，不是额外运行 ASR 得到的部署系统。
在线回放保留决定之前已经说出的内容；理想回放可从事件开始就屏蔽，不能作为纯在线系统报告。
两种方式都使用已知事件起止时间。探针和文字门控的区间重叠，不据此宣称前者显著更准。

可用于报告的英文图注：

> Measured gate outcomes on 55 scripts valid in every event cell. Left: online replay response rates for genuine interruptions and related side-talk. Right: interruption response minus the mean response across four side-talk cells, with 95% script-paired bootstrap intervals. The probe threshold is fixed at 0. Ideal replay, oracle labels and a words-only gate with a perfect transcript are references. Both replay modes use known event boundaries; values retain the source tables' rounding.

图 1 和图 2 的无门控 Moshi 行来自两次评审，所以存在几个百分点的差异；脚本分别保留它们，不拼接为同一行。

## 图 3：隐状态里是否能读出听话人

![探针结果](03_probe_auc.png)

来源：`pace/results/dialogue/probe_v1/probe_auc.csv`，保留原始 CSV 精度。
训练侧 450 条，测试侧 180 条，后者为 60 段脚本各三个事件。
图左比较句内平均、句末单帧、句首共享开头对照；图右比较各层在事件句末前后的单帧结果。
每帧 80 ms；误差条或阴影使用已报告的 95% 按脚本 bootstrap 区间。

AUC 描述“能不能从内部信息分出听话人”，不是语音助手回应正确率。
句内平均看完了整个事件，不能当成提前在线判断；图右的单帧结果也不是累积前缀平均的流式曲线。
探针能读出来，不自动等于模型行为已经用上这条信息。

可用于报告的英文图注：

> Addressee decoding from base Moshi hidden states, fitted on 450 training clips and evaluated on 180 test clips from 60 scripts. Left: event-mean, event-end single-frame and early shared-opening control features across layers. Right: single-frame probes at offsets from the event end (80 ms per frame). Error bars and shading denote 95% script-bootstrap intervals. AUC measures decoding, not response accuracy; the event mean requires the full event.

## 数据核对范围

- 45 个主表单元格：逐条标签重算、两个评审票数完整、有效样本数、取整比例均一致。
- 12 行门控结果：两种回放模式、主规则和探索阈值均保留；确认来源是实测，检查区间和样本数。
- 28 行探针结果：4 层 × 7 类特征，检查划分、数值范围、唯一性和区间。
- 图片经过打开查看，PDF 为单独的可导出文件。

后续实验更新了这些来源时，重跑脚本即可。若系统列表、事件格、评审数或探针特征网格改变，脚本会报错，提示先更新对应映射与图注。
