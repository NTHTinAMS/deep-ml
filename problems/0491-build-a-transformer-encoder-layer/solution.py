import numpy as np

def softmax(X):
    X_maxes = X.max(axis=2, keepdims=True)
    return np.exp(X - X_maxes) / np.sum(np.exp(X - X_maxes), axis=2, keepdims=True)

def add_norm(O, X, g, b, eps):
    tot = O + X
    mu = tot.mean(axis=2, keepdims=True)
    var = tot.var(axis=2, keepdims=True)
    return g * (tot - mu) / np.sqrt(var + eps) + b

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    bs, sl, dm = X.shape
    dk = dm / num_heads

    Q = X @ weights['W_q']
    K = X @ weights['W_k']
    V = X @ weights['W_v']

    Q_heads = np.array_split(Q, num_heads, axis=2)
    K_heads = np.array_split(K, num_heads, axis=2)
    V_heads = np.array_split(V, num_heads, axis=2)

    AW = []
    for Qh, Kh, Vh in zip(Q_heads, K_heads, V_heads):
        AWh = softmax(Qh @ Kh.swapaxes(-1, -2) / np.sqrt(dk)) @ Vh 
        AW.append(AWh)
    
    O = np.concatenate(AW, axis=2) @ weights['W_o']

    P = add_norm(O, X, weights['gamma1'], weights['beta1'], eps)

    FFN = np.maximum(0, P @ weights['W1'] + weights['b1']) @ weights['W2'] + weights['b2']

    return add_norm(FFN, P, weights['gamma2'], weights['beta2'], eps)


