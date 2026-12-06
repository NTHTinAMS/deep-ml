import torch

def add_bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # TODO: add b to every row of x using broadcasting
    x = torch.as_tensor(x)
    b = torch.as_tensor(b)

    return x + b
