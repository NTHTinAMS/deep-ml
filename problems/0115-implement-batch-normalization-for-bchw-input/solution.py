import numpy as np

def batch_normalization(
    X: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray = None,
    running_var: np.ndarray = None,
    momentum: float = 0.1,
    epsilon: float = 1e-5,
    training: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform Batch Normalization on BCHW input.
    
    Args:
        X: Input array of shape (B, C, H, W)
        gamma: Scale parameter of shape (1, C, 1, 1)
        beta: Shift parameter of shape (1, C, 1, 1)
        running_mean: Running mean for inference, shape (1, C, 1, 1)
        running_var: Running variance for inference, shape (1, C, 1, 1)
        momentum: Momentum for updating running statistics (following PyTorch convention)
        epsilon: Small constant for numerical stability
        training: If True, use batch statistics; if False, use running statistics
    
    Returns:
        Tuple of (normalized_output, updated_running_mean, updated_running_var)
    """
    # Your code here
    running_mean = running_mean if not running_mean is None else 0.0
    running_var = running_var if not running_var is None else 1.0


    mean = running_mean if not training else np.mean(X, axis=(0,2,3), keepdims=True)
    # print(mean)
    var = running_var if not training else np.var(X, axis=(0,2,3), keepdims=True, ddof=0)

    # print(var,end="\n\n")
    # print(np.std(X,axis=0), end="\n\n")

    X_norm = (X - mean) / np.sqrt(var + epsilon)
    y = gamma * X_norm + beta
    upd_running_mean = (1-momentum) * running_mean + momentum * mean
    upd_running_var = (1-momentum) * running_var + momentum * var
    
    return (y, upd_running_mean, upd_running_var)
    # return (0,0,0)