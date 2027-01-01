# Transformer 机制可解释性复现实验

**在 GPT-2 Small 上做可复现的机制可解释性复现：定位归纳头候选，并用零消融检验因果作用。**

[English](README.md) | 简体中文

> **项目状态：** 这是学习与个人作品性质的早期复现项目，已跑通第一轮完整闭环：数值基线 → 注意力头观察性筛选 → 因果消融 → 保存结果与实验图。它不是原创论文成果，也不宣称达到 SOTA。

## 为什么做这个项目

GPT-2 Small 是开放权重的 decoder-only Transformer，有 12 层、12 个注意力头，规模足够小，可以在 4GB 英伟达笔记本显卡上打开分析；同时又保留现代大语言模型的基本结构。本项目只研究一个具体问题：

> **哪些注意力头学会了利用上下文里重复出现的词，把“上一次出现之后那个 token”复制过来？**

具有这种行为的头叫 **归纳头（induction head）**：当 `w_i` 再次出现时，它关注第一段里上一次 `w_i` 后面的 `w_(i+1)`，从而帮助模型预测下一个词也是 `w_(i+1)`。

我们不训练 GPT-2；我们加载已经训练好的权重，用 PyTorch Hook 抓取内部激活，再对内部激活做干预。

## 核心结果

| 验证环节 | 实际结果 |
|---|---|
| 模型加载与激活捕获 | 用 `TransformerBridge.boot_transformers("gpt2")` 在 CUDA 上加载；6 个 token 的输入一次前向得到 **493 项激活缓存**；峰值显存 **625.9 MB** |
| 与原生 Hugging Face 对齐 | 相同 `input_ids`、float32 eager attention，3 个测试句的 logits 最大绝对误差 **6.48e-05** |
| 归纳头候选定位 | 12×12 个注意力头中排名前五：**L5.H5 (0.898)**、**L6.H9 (0.844)**、**L5.H1 (0.824)**、**L7.H10 (0.789)**、**L7.H2 (0.635)** |
| 因果零消融 | 五个候选头联合消融后，第二段有效位置预测准确率 **94.3% → 31.8%**，交叉熵 **0.856 → 3.158** |
| 对照实验 | 同层低归纳得分三头联合消融：准确率 **94.3% → 94.3%**（交叉熵 0.856 → 0.804），第一段始终为随机水平（0%） |

以上都是本机真实运行结果；完整表格、逐种子数据和注意事项见 [`experiments/RESULTS.md`](experiments/RESULTS.md)。

## 图表

### 1. 12×12 注意力头的归纳得分热力图

![GPT-2 Small 归纳得分热力图](docs/figures/fig1_induction_score_heatmap.png)

对 8 组随机重复序列取平均，统计第二段 `w_i` 对第一段后继 `w_(i+1)` 的注意力权重。归纳模式主要出现在第 5–7 层，最浅层几乎没有。红星标出用于消融的五个候选头。

### 2. 零消融选择性地破坏复制行为

![消融实验准确率与交叉熵柱状图](docs/figures/fig2_ablation_summary.png)

统计第二段有效位置 `w1..w11`（第二段第一个回绕位置 `w0` 没有更早的重复提示，因此单独排除）。单独去掉某个头只有部分或混合影响，说明存在冗余；五个候选一起去掉后性能大幅崩塌；同层低归纳得分的三个对照头一起消融几乎没有影响。我们同时报告 Top-1 准确率与交叉熵，因为二者在单头消融时可能不一致。

### 3. 真实的注意力模式长什么样

![前一个 token 头与两个归纳候选头的注意力表](docs/figures/fig3_attention_patterns.png)

对固定序列 `garden light table … | garden light table …` 取出的真实 24×24 因果注意力表。**L4.H11** 是典型的前一个 token 头（明亮斜线）。**L5.H5** 和 **L6.H9** 在第二段出现归纳模式：Query 关注第一段中上一个词的后继位置（绿色框内）。

## 实验脚本

| 脚本 | 作用 | 保存的证据 |
|---|---|---|
| [`experiments/00_load_gpt2_smoke.py`](experiments/00_load_gpt2_smoke.py) | 加载 GPT-2 Small，分词、前向、缓存 493 项激活，查看概率前五的下一词 | 运行记录见 `experiments/RESULTS.md` |
| [`experiments/01_bridge_hf_parity.py`](experiments/01_bridge_hf_parity.py) | 验证 TransformerBridge 与原生 Hugging Face `GPT2LMHeadModel` 数值一致 | 最大绝对误差 `6.48e-05`，通过 |
| [`experiments/02_find_induction_heads.py`](experiments/02_find_induction_heads.py) | 构造 8 组随机重复词序列，计算各层各头归纳得分与前一位置得分 | `outputs/02_induction_scores.pt`（本地生成，Git 不跟踪） |
| [`experiments/03_ablate_induction_heads.py`](experiments/03_ablate_induction_heads.py) | 将指定头的输出 `z` 置零，对比基线、单头、累积 Top-k 与对照头 | `outputs/03_ablation_results.json`（本地生成，Git 不跟踪） |
| [`experiments/04_make_figures.py`](experiments/04_make_figures.py) | 从保存的结果和一次模型前向生成三张实验图 | [`docs/figures/`](docs/figures) 下的 PNG |

`lessons/` 是面向初学者的原创可运行教学脚本，包括张量、Softmax、自动求导、训练小线性网络和 PyTorch Hook，不是从教程复制来的代码。

## 交互式可视化应用

`app.py` 是基于同一套可复现后端（`interp_lab/`）开发的 **Streamlit** 交互应用：

- 输入自己的英文提示词（演示中最多处理含 BOS 的 48 个 token）；
- 选择 12 层 × 12 个注意力头中的任意一个，或一键跳到候选头 **L5.H5、L6.H9、L5.H1** 以及前一 token 对照头 **L4.H11**；
- 实时查看带 token 标签的因果注意力热图，以及该头的“对前一个 token 的注意力”“对自身的注意力”和最后一个 Query 最关注的 Key；
- 与保存的归纳得分热力图、零消融柱状图、真实注意力模式图对照，区分“实时观察”与“基准实验结论”。

```powershell
# 在项目根目录运行（模型权重应已缓存）
.\.venv\Scripts\streamlit.exe run app.py
# 打开终端提示的地址，通常为 http://localhost:8501
```

模型推理后端不依赖 Streamlit，使用标准库 `unittest` 覆盖；界面则使用 `streamlit.testing.v1.AppTest` 做无浏览器交互测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

预期：**9 个测试全部通过**（6 个后端测试 + 3 个 Streamlit 交互测试）。该应用是对预训练 GPT-2 Small 的可视化分析，不是微调模型或在线托管服务。

想系统掌握项目原理、实验设计和面试/复试问答，可配合阅读中文自测提纲 [`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md)。

## 快速复现

实测环境：**Windows 11、Python 3.11.9、PyTorch 2.14.1+cu126、TransformerLens 4.5.0、NVIDIA GeForce RTX 3050 Laptop GPU（4GB）**。

```powershell
# 1. 在项目根目录创建独立的 Python 3.11 环境
py -3.11 -m venv .venv

# 2. 安装依赖（requirements.txt 已包含 PyTorch CUDA 12.6 索引）
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. 按顺序复现全部实验与图表
.\.venv\Scripts\python.exe .\scripts\reproduce_all.py
```

- 脚本默认把 `HF_HOME` 设为项目内的 `.cache/huggingface`，首次运行下载 GPT-2 Small（约 550MB），以后离线使用本地缓存。
- 生成的实验产物为 `outputs/02_induction_scores.pt`、`outputs/03_ablation_results.json` 和 `docs/figures/` 下三张图；`.cache/` 与 `outputs/` 不会提交到 Git。
- 如果模型已经缓存在别处，可先把 `HF_HOME` 指向现有缓存目录。

## 目录结构

```text
.
├── experiments/       # 00 冒烟 → 01 数值对齐 → 02 候选筛选 → 03 因果消融 → 04 出图
├── lessons/           # 原创 PyTorch 基础教学与练习
├── interp_lab/        # 可复用的模型加载与注意力分析后端（不依赖 Streamlit）
├── app.py             # Streamlit 交互式注意力分析应用
├── tests/             # 后端单元测试 + Streamlit 无头交互测试
├── .streamlit/        # 应用主题与关闭遥测配置
├── docs/figures/      # README 使用的实验图
├── docs/STUDY_GUIDE.md # 中文原理自测、30 秒口述与高频追问
├── outputs/           # 本地生成的原始结果（被 .gitignore 排除）
├── scripts/           # PowerShell 一键复现脚本
├── requirements.txt
└── LICENSE            # 本项目原创代码与图表使用 MIT
```

## 结论的边界与局限

- **注意力得分只是相关性证据。** 归纳得分高只值得进一步做因果实验，不能单独证明机制。
- **联合消融是较强因果证据，但不能证明唯一性。** L5.H5 的单头影响最大，其他头体现部分冗余；一个低归纳得分的头 L2.H0 单独消融也会伤害性能，所以“归纳得分低”不等于“这个头不重要”。
- **准确率与损失可能背离。** 例如单独消融 L5.H1 后，第二段交叉熵上升，但 Top-1 准确率略升；因此需要同时报告多个指标和逐位置结果。
- **实验规模有限。** 目前只验证了一个模型 GPT-2 Small、8 组合成重复序列、12 个单 token 英文词、固定种子族；不能直接外推到前沿大模型或所有语言现象。
- 后续计划：更多随机种子、真实文本验证、激活修补（activation patching）、跨模型比较以及交互式可视化应用。

## 来源、致谢与 AI 辅助声明

- 模型：OpenAI **GPT-2**（Radford et al., 2019），通过 Hugging Face Transformers 加载。
- 工具：**TransformerLens 4.5.0**（新版 `TransformerBridge` 接口）。
- 科学问题来源：归纳头与上下文学习相关研究，例如 Olsson et al., *In-context Learning and Induction Heads* (2022) 等机制可解释性工作。本项目是复现和验证，不声称首次发现这些现象。
- **本仓库所有脚本、测量、图表与教学材料为该项目原创编写**，没有拷贝第三方教程代码；第三方库保留各自许可证。
- **开发透明说明：** 这是 `stand94` 在 AI 编程助手（DeepSeek Harness）辅助下完成的学习型个人作品。所有实验与数值都在本机实际运行并核对；仓库明确区分“复现”和“原创科研发现”。

## 许可证

本仓库原创代码与图表采用 [MIT 许可证](LICENSE)。GPT-2 权重及第三方依赖遵守其各自条款。
