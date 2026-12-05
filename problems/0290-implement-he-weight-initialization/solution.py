import numpy as np

def he_initialization(n_in: int, n_out: int, mode: str = 'fan_in', distribution: str = 'normal', seed: int = None) -> np.ndarray:
    """
    Implement He (Kaiming) weight initialization.
    
    Parameters:
    n_in: number of input units
    n_out: number of output units
    mode: 'fan_in' or 'fan_out'
    distribution: 'normal' or 'uniform'
    seed: random seed for reproducibility
    
    Returns:
    numpy array of shape (n_in, n_out) with He-initialized weights
    """
    if not seed is None:
        np.random.seed(seed)
    
    n = n_in if mode is "fan_in" else n_out

    if distribution == 'normal':
        sigma = np.sqrt(2 / n)
        return np.random.normal(0, sigma, (n_in, n_out))
    
    else:
        limit = np.sqrt(6 / n)
        return np.random.uniform(-limit, limit, (n_in, n_out))