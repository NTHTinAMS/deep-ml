import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return torch.matmul(X, W_q), torch.matmul(X, W_k), torch.matmul(X, W_v)

def softmax(X):
    X_maxes = X.max(dim=1, keepdim=True).values
    return torch.exp(X-X_maxes) / torch.sum(torch.exp(X-X_maxes), dim=1, keepdim=True)

def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute masked self-attention.
    """
    # Your code here
    d = torch._shape_as_tensor(Q)[1]
    return softmax(Q @ K.T / torch.sqrt(d) + mask) @ V