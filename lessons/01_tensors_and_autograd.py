"""第 1 课：张量、Softmax、自动求导与 Hook。

运行方式（在本项目目录下）：
    .venv\\Scripts\\python.exe lessons\\01_tensors_and_autograd.py

这一课只建立后面做 GPT-2 可解释性实验需要的直觉：
1. 张量就是高维数组，attention 的分数本质上也是矩阵运算；
2. requires_grad=True 时，PyTorch 会记录计算图，backward() 自动算梯度；
3. Hook 可以在不修改模型源码的情况下，看到每一层的输入和输出。
"""

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# Windows 终端默认可能不是 UTF-8，这里固定编码，中文提示才不会乱码。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 固定随机种子，保证每次运行看到同样的数字。
torch.manual_seed(42)
torch.set_printoptions(precision=4, sci_mode=False)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("=" * 64)

# ---------------------------------------------------------------------------
# 1. 张量：从标量、向量、矩阵到高维数组
# ---------------------------------------------------------------------------
print("\n[1] Tensor shapes")
scalar = torch.tensor(3.0)
vector = torch.tensor([1.0, 2.0, 3.0])
matrix = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("scalar shape:", tuple(scalar.shape))
print("vector shape:", tuple(vector.shape))
print("matrix shape:", tuple(matrix.shape))
print("matrix:\n", matrix)

# 两个二维矩阵相乘：左边列数必须等于右边行数。
left = torch.randn(2, 3)
right = torch.randn(3, 4)
product = left @ right
print("left", tuple(left.shape), "right", tuple(right.shape), "@ ->", tuple(product.shape))
print("=" * 64)

# ---------------------------------------------------------------------------
# 2. Softmax 与温度：GPT 里注意力权重就是这样归一化的
# ---------------------------------------------------------------------------
print("\n[2] Softmax = turning scores into weights that sum to 1")
scores = torch.tensor([2.0, 1.0, 0.1])
weights = F.softmax(scores, dim=0)
print("scores:        ", scores)
print("weights:       ", weights)
print("sum of weights:", weights.sum().item())

# 温度越低，分布越尖（更集中）；温度越高，分布越平（更均匀）。
for temperature in [0.5, 1.0, 2.0]:
    weights_t = F.softmax(scores / temperature, dim=0)
    print(f"temperature={temperature:<3} ->", weights_t)
print("=" * 64)

# ---------------------------------------------------------------------------
# 3. 自动求导：不需要手推反向传播公式，PyTorch 会记录计算图
# ---------------------------------------------------------------------------
print("\n[3] Autograd on a quadratic")
# 数学：y = x^2 + 2x + 1
# 导数：dy/dx = 2x + 2；当 x=3 时，导数是 8。
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1
y.backward()  # 从 y 往回求导
print("x =", x.item(), "y =", y.item(), "dy/dx =", x.grad.item())

print("\n[3b] Gradients of a tiny linear combination")
# 线性组合：prediction = w1*x1 + w2*x2 + b
w = torch.tensor([1.5, -2.0], requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
inputs = torch.tensor([2.0, 3.0])
target = torch.tensor(4.0)

prediction = (w * inputs).sum() + b
loss = (prediction - target) ** 2
loss.backward()

print("prediction:", prediction.item())
print("target:    ", target.item())
print("loss:      ", loss.item())
print("grad w:    ", w.grad)
print("grad b:    ", b.grad)
# 对照手算：dL/dpred = 2*(prediction-target)，再乘上 x1、x2 就是 w 的梯度。
# 梯度告诉我们：w 往哪个方向改，loss 会上升；所以训练时往反方向走。
print("=" * 64)

# ---------------------------------------------------------------------------
# 4. Hook：不改模型源代码，也能拿到每一层的输入/输出
# ---------------------------------------------------------------------------
print("\n[4] A forward hook on a linear layer")
layer = nn.Linear(in_features=3, out_features=2)
batch = torch.randn(5, 3)  # 5 个样本，每个样本 3 个特征

captured = {}


def inspect_inputs_and_outputs(module, args, output):
    """PyTorch 会在 layer(x) 执行完后调用这个函数。"""
    captured["input"] = args[0].detach()
    captured["output"] = output.detach()
    print("hook fired! input shape:", tuple(args[0].shape), "output shape:", tuple(output.shape))


handle = layer.register_forward_hook(inspect_inputs_and_outputs)
outputs = layer(batch)
handle.remove()  # 用完要移除，避免重复触发

print("captured input[0]: ", captured["input"][0])
print("captured output[0]:", captured["output"][0])
print("=" * 64)

print("\nLesson 1 finished. 下一课我们用 nn.Module 和优化器训练一个小模型。")
