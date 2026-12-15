import numpy as np

def softmax(X):
    X_maxes = X.max(axis=2, keepdims=True)
    return np.exp(X-X_maxes) / np.sum(np.exp(X-X_maxes), axis=2, keepdims=True)

def attention(Q, K, V):
    """
    Compute attention over a sequence.
    
    Args:
        Q: Query matrix, shape (batch_size, query_len, dim)
        K: Key matrix, shape (batch_size, key_len, dim)
        V: Value matrix, shape (batch_size, key_len, dim)
    
    Returns:
        output: Attended values, shape (batch_size, query_len, dim)
    
    The attention mechanism should:
    1. Compute compatibility between queries and keys
    2. Convert to attention weights (non-negative, sum to 1)
    3. Use weights to compute weighted sum of values
    """
    batch_size, query_len, dim = Q.shape
    _, key_len, _ = K.shape
    
    # Your implementation here
    # Hint: Think about how queries "ask questions" and keys "provide answers"
    att_w = softmax(np.einsum('bqd,bdk->bqk', Q, K.mT) / np.sqrt(dim))
    w_sum = np.einsum('bqk,bkd->bqd', att_w, V)
    return w_sum
