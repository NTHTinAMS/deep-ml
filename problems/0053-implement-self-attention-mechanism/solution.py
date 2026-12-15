import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = torch.matmul(X, W_q)
    K = torch.matmul(X, W_k)
    V = torch.matmul(X, W_v)
    return Q, K, V

def softmax(X):
    X_maxes = X.max(dim=1, keepdim=True).values
    return torch.exp(X-X_maxes) / torch.sum(torch.exp(X-X_maxes), dim=1, keepdim=True)

    # return torch.exp(X) / torch.sum(torch.exp(X))

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)

    Returns:
        Attention output of shape (seq_len, d_v)
    """
    # Your code here
    d = torch._shape_as_tensor(Q)[1]
    return softmax(Q @ K.T / torch.sqrt(d)) @ V
