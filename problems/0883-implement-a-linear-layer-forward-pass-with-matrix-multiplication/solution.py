import torch

def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # TODO: implement y = x W^T + b using PyTorch ops
    x = torch.as_tensor(x)
    W = torch.as_tensor(W)
    b = torch.as_tensor(b)

    return x @ W.T + b
