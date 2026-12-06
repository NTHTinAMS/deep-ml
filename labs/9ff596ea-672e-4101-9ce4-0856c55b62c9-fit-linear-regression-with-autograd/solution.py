import torch
import numpy as np


def fit_linear_regression(X, y, lr=0.1, steps=500):
    N, D = X.shape
    def He(shape):
        limit = np.sqrt(6 / shape[0])
        return np.random.uniform(-limit, limit, shape)
    
    y = y.ravel()
    w = torch.as_tensor(He((D,)), dtype=torch.float32).requires_grad_(True)
    b = torch.tensor(0.0, requires_grad=True)

    for _ in range(steps):
        w.grad = None
        b.grad = None

        loss = torch.mean((X @ w + b - y) ** 2)
        loss.backward()

        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
    
    return w.detach(), b.detach()
