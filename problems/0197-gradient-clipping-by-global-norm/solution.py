import numpy as np

def clip_gradients_by_global_norm(gradients: list[list[float]], max_norm: float) -> list[list[float]]:
    """
    Clip gradients by global norm.
    
    Args:
        gradients: List of gradient arrays
        max_norm: Maximum allowed global norm
    
    Returns:
        List of clipped gradient arrays
    """
    # Your code here
    res = []
    g_norm = 0.0
    for grad in gradients:
        for g in grad:
            g_norm += g**2
    g_norm = np.sqrt(g_norm)

    for grad in gradients:
        n = len(grad)
        g = np.array(grad)
       
        if g_norm > max_norm:
            res.append((g / (g_norm/max_norm) ).tolist())
        else:
            res.append(grad)
    return res
