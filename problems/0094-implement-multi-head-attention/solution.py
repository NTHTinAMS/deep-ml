import torch

def compute_qkv(X, W_q, W_k, W_v): 
    return X @ W_q, X @ W_k, X @ W_v

def softmax(X):
    X_maxes = X.max(dim=1, keepdim=True).values
    return torch.exp(X-X_maxes) / torch.sum(torch.exp(X-X_maxes), dim=1, keepdim=True)

def self_attention(Q, K, V): 
    d = torch._shape_as_tensor(Q)[1]
    return softmax(Q @ K.T / torch.sqrt(d)) @ V

def multi_head_attention(Q, K, V, n_heads): 
    Q_heads = torch.chunk(Q, chunks=n_heads, dim=1)
    K_heads = torch.chunk(K, chunks=n_heads, dim=1)
    V_heads = torch.chunk(V, chunks=n_heads, dim=1)

    attention_heads = []
    for Q, K, V in zip(Q_heads, K_heads, V_heads):
        attention_heads.append(self_attention(Q, K, V))
    
    return torch.cat(attention_heads, dim=1)