# Transformer Interpretability Lab

> 一个持续公开记录的机制可解释性学习与复现项目：用 PyTorch 和 TransformerLens 打开小语言模型，看看注意力头到底在做什么。

**状态**：已跑通 GPT-2 Small 加载、激活缓存、原生数值一致性，以及归纳头候选筛选与消融验证；下一步做激活修补与更细的因果分析。

## 目标

- 理解 GPT-2 Small 等小模型内部的注意力模式、激活和因果机制
- 复现并核验归纳头（induction heads）和激活修补（activation patching）等可解释性分析
- 把过程写成可读、可运行、可复现的代码和实验记录，而不是只跑一个 demo

目前处于学习基础阶段，尚未产生最终实验结论。

## 已经完成

- [x] 建立独立、可复现的 Python 3.11 环境
- [x] 验证 CUDA 可用（NVIDIA GeForce RTX 3050 Laptop GPU，4GB）
- [x] 第 1 课：张量、Softmax、自动求导与 PyTorch Hook
- [x] 第 2 课：用 `nn.Module`、MSELoss 和 SGD 训练单层网络学习 `y = 2x + 1`
- [x] 正式复现阶段 0：用 TransformerLens 4.5 `TransformerBridge` 加载 GPT-2 Small，跑通 GPU 前向传播并缓存 493 个激活
- [x] 正式复现阶段 1：在相同 input_ids 下与原生 Hugging Face `GPT2LMHeadModel` 对齐 logits，三个测试句子的最大绝对误差 `6.48e-05`
- [x] 实验 02：在 8 组随机重复词序列上计算 12×12 个头的归纳得分，定位 L5.H5、L6.H9、L5.H1、L7.H10、L7.H2 等待选头
- [x] 实验 03：对这 5 个头做零消融；同时消融后，第二段预测准确率从 86.5% 降至 29.2%、排除回绕位置后从 94.3% 降至 31.8%，第一段对照几乎不变；同层低归纳得分对照 trio 几乎无影响

完整数值记录见 [`experiments/RESULTS.md`](experiments/RESULTS.md)。

## 目录

- `lessons/`：由浅入深的小课、练习与可运行脚本
  - `01_tensors_and_autograd.py`：第一课，理解张量形状、Softmax、反向传播与 Hook
  - `01_exercise.py`：第一课动手练习
  - `02_train_tiny_network.py`：第二课，训练单层网络并观察参数被梯度更新
- `experiments/`：正式复现实验与结果
  - `00_load_gpt2_smoke.py`：加载 GPT-2 Small、前向传播、缓存激活、查看下一 token 预测
  - `01_bridge_hf_parity.py`：验证 TransformerBridge 与原生 Hugging Face 的 logits 数值一致
  - `02_find_induction_heads.py`：在重复 token 序列上测量各层各头的归纳得分与前一个 token 得分
  - `03_ablate_induction_heads.py`：对候选头做 zero ablation，比较第二段/第一段预测损失与准确率及对照头
  - `RESULTS.md`：真实运行结果与复现命令

## 技术环境

| 组件 | 版本 |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.14.1+cu126 |
| TransformerLens | 4.5.0 |
| NumPy | 2.4.6 |

模型权重缓存在项目内 `.cache/huggingface/`（已被 `.gitignore` 忽略，不提交大文件）。

## 运行第一课

```powershell
cd projects\transformer-interp-lab
.\.venv\Scripts\python.exe .\lessons\01_tensors_and_autograd.py
```

## 说明

这是一个学习与复现项目。参考的论文、教程和开源库会在 README 与代码中明确标注来源；`lessons/` 里的入门脚本为本项目原创。后续实验会区分“复现自哪里”和“我们自己的改动/验证”，不把第三方成果说成自己的。
