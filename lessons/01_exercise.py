"""Tiny exercise: change 3.0 on the next line to 5.0, then save."""

import torch

x = torch.tensor(5.0, requires_grad=True)  # <-- 只改这一行的 3.0
y = x ** 2 + 2 * x + 1
y.backward()

print("x =", x.item())
print("y =", y.item())
print("dy/dx =", x.grad.item())
