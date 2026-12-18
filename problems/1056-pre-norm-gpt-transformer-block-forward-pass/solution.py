import numpy as np

def softmax(X):
    X_maxes = X.max(axis=2, keepdims=True)
    return np.exp(X - X_maxes) / np.sum(np.exp(X - X_maxes), axis=2, keepdims=True)

def create_mask(sl):
    row = np.arange(sl)
    col = np.arange(sl)[:, None]
    return np.where(row <= col, 0, -np.inf)

def add_norm(O, X, g, b, eps=1e-5):
    tot = O 
    mu = tot.mean(axis=2, keepdims=True)
    var = tot.var(axis=2, keepdims=True)
    return g * (tot - mu) / np.sqrt(var + eps) + b + X

def GELU(X):
    return 0.5 * X * (1 + np.tanh(np.sqrt(2/np.pi) * (X + 0.044715 * X**3)))


def pre_norm_transformer_block(X, weights, num_heads):
    
    bs, sl, dm = X.shape
    dk = dm / num_heads

    Q = X @ weights['W_q']
    K = X @ weights['W_k']
    V = X @ weights['W_v']

    Q_heads = np.array_split(Q, num_heads, axis=2)
    K_heads = np.array_split(K, num_heads, axis=2)
    V_heads = np.array_split(V, num_heads, axis=2)

    M = create_mask(sl)
    AW = []
    for Qh, Kh, Vh in zip(Q_heads, K_heads, V_heads):
        
        AWh = softmax(Qh @ Kh.swapaxes(-1, -2) / np.sqrt(dk) + M) @ Vh 
        AW.append(AWh)
    
    O = np.concatenate(AW, axis=2) @ weights['W_o']

    P = add_norm(O, X, weights['ln1_gamma'], weights['ln1_beta'])

    FFN = GELU(P @ weights['W_ff1'] + weights['b_ff1']) @ weights['W_ff2'] + weights['b_ff2']

    return P + FFN
