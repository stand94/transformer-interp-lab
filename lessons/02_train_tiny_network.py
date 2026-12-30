"""第 2 课：用 nn.Module、损失函数和优化器训练一个小网络。

任务：只给模型看 (x, y) 数据，让它自己学出 y = 2x + 1。
这看起来很简单，但 GPT 训练用的是同一套循环：
    前向计算 -> 计算 loss -> backward() 求梯度 -> optimizer.step() 更新参数
"""

import sys

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

torch.manual_seed(7)
torch.set_printoptions(precision=4, sci_mode=False)

# ---------------------------------------------------------------------------
# 1. 准备数据：真实规律是 y = 2x + 1，但模型一开始并不知道 2 和 1
# ---------------------------------------------------------------------------
x = torch.arange(0.0, 10.0).unsqueeze(1)  # 形状 (10, 1)：10 个样本，每个 1 个特征
y_true = 2 * x + 1
print("input x shape:", tuple(x.shape), "| target y shape:", tuple(y_true.shape))


# ---------------------------------------------------------------------------
# 2. 定义模型：继承 nn.Module，在 forward 里写计算过程
# ---------------------------------------------------------------------------
class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(in_features=1, out_features=1)

    def forward(self, inputs):
        return self.linear(inputs)


model = TinyLinear()
w0 = model.linear.weight.item()
b0 = model.linear.bias.item()
print(f"\n初始参数（随机初始化的）: weight={w0:.4f}, bias={b0:.4f}")

# ---------------------------------------------------------------------------
# 3. 选择损失函数和优化器
# ---------------------------------------------------------------------------
loss_function = nn.MSELoss()  # 均方误差：(预测值-真实值)^2 的平均
# lr 是学习率：每次只往梯度反方向走一小步，太大可能震荡，太小会学得很慢
optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

print("\n开始训练：")
epochs = 800
checkpoints = {0, 1, 9, 49, 199, epochs - 1}

for epoch in range(epochs):
    optimizer.zero_grad()  # 清空上一步残留的梯度
    predictions = model(x)  # 前向传播：用当前参数算预测值
    loss = loss_function(predictions, y_true)  # 计算预测和答案差多少
    loss.backward()  # 反向传播：自动算出每个参数的梯度

    if epoch == 0:
        print("第 1 步反向传播后的梯度:")
        print("  weight.grad =", model.linear.weight.grad.item())
        print("  bias.grad   =", model.linear.bias.grad.item())

    optimizer.step()  # 用梯度更新参数：param = param - lr * grad

    if epoch in checkpoints:
        print(
            f"  epoch {epoch + 1:>3}: "
            f"weight={model.linear.weight.item():.4f}, "
            f"bias={model.linear.bias.item():.4f}, "
            f"MSE loss={loss.item():.4f}"
        )

# ---------------------------------------------------------------------------
# 4. 训练结果：看看模型学到的参数和真实规律 2x + 1 有多接近
# ---------------------------------------------------------------------------
w = model.linear.weight.item()
b = model.linear.bias.item()
print("\n训练后的模型：")
print(f"  学到的 weight = {w:.4f}（真实值 2）")
print(f"  学到的 bias   = {b:.4f}（真实值 1）")
print(f"  也就是说它学到的规则大约是: y = {w:.2f}x + {b:.2f}")

with torch.no_grad():  # 只做预测、不记录梯度时可以省显存
    test_x = torch.tensor([[10.0], [20.0]])
    test_prediction = model(test_x)
print("  模型预测: x=10 ->", round(test_prediction[0].item(), 3), "| x=20 ->", round(test_prediction[1].item(), 3))
print("  正确答案: x=10 -> 21       | x=20 -> 41")
print("\nLesson 2 finished.")
