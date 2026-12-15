import numpy as np

def softmax(X):
    X_maxes = X.max(axis=1, keepdims=True)
    return np.exp(X-X_maxes) / np.sum(np.exp(X-X_maxes), axis=1, keepdims=True)

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None) -> tuple:
    """
    Compute Scaled Dot-Product Attention.
    
    Args:
        Q: Query matrix of shape (seq_len_q, d_k)
        K: Key matrix of shape (seq_len_k, d_k)
        V: Value matrix of shape (seq_len_k, d_v)
        mask: Optional binary mask of shape (seq_len_q, seq_len_k)
    
    Returns:
        Tuple of (output, attention_weights)
    """
    # Your code here
    if mask is None:
        mask = 0.0
    else:
        mask = np.where(mask, 1., -np.inf)
    d = Q.shape[1]
    attention_weights = Q @ K.T / np.sqrt(d) + mask
    return softmax(attention_weights) @ V, softmax(attention_weights)
    