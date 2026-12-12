import numpy as np


def bn_transform(X, gamma, beta, eps=1e-5):
    """Batch-normalize each column of the (m, d) mini-batch X, then scale by gamma and shift by beta."""
    mu = np.mean(X, axis=0, keepdims=True)
    sigma = np.std(X, axis=0, keepdims=True)

    X_norm = (X - mu) / np.sqrt(sigma**2 + eps) 
    return gamma * X_norm + beta
