import torch

def layer_normalization(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, epsilon: float = 1e-5) -> torch.Tensor:
    """
    Perform Layer Normalization.
    """
    # Your code here
    mean = torch.mean(X, dim=(2,), keepdim=True)
    var = torch.var(X, dim=(2,), keepdim=True, unbiased=False)
    X_norm = (X - mean) / torch.sqrt(var + epsilon)

    return gamma * X_norm + beta