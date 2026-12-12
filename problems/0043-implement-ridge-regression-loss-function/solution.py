import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    # Your code here
    n = len(X)
    return (1/n) * np.sum((w @ X.T -y_true)**2) + alpha * np.sum(w**2)
