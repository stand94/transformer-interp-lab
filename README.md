# Transformer Interpretability Lab

> 一个持续公开记录的机制可解释性学习与复现项目：用 PyTorch 和 TransformerLens 打开小语言模型，看看注意力头到底在做什么。

**状态**：刚刚起步，正在打基础和做最小可复现实验。这里的代码、脚本和实验记录都会随学习进度真实更新。

## 目标

- 理解 GPT-2 Small 等小模型内部的注意力模式、激活和因果机制
- 复现并核验归纳头（induction heads）和激活修补（activation patching）等可解释性分析
- 把过程写成可读、可运行、可复现的代码和实验记录，而不是只跑一个 demo

目前处于学习基础阶段，尚未产生最终实验结论。

## 已经完成

- [x] 建立独立、可复现的 Python 3.11 环境
- [x] 验证 CUDA 可用（NVIDIA GeForce RTX 3050 Laptop GPU，4GB）
- [x] 第 1 课：张量、Softmax、自动求导与 PyTorch Hook

## 目录

- `lessons/`：由浅入深的小课与可运行脚本
- `lessons/01_tensors_and_autograd.py`：第一课，理解张量形状、Softmax、反向传播与 Hook

## 技术环境

| 组件 | 版本 |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.14.1+cu126 |
| TransformerLens | 4.5.0 |
| NumPy | 2.4.6 |

## 运行第一课

```powershell
cd projects\transformer-interp-lab
.\.venv\Scripts\python.exe .\lessons\01_tensors_and_autograd.py
```

## 说明

这是一个学习与复现项目。参考的论文、教程和开源库会在 README 与代码中明确标注来源；`lessons/` 里的入门脚本为本项目原创。后续实验会区分“复现自哪里”和“我们自己的改动/验证”，不把第三方成果说成自己的。
