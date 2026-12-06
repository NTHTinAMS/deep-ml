import numpy as np


def activation_health(acts, threshold=0.97):
    """One dict per layer: mean, std, saturated (% of values with |t| > threshold) and dead (neuron indices)."""
    lst_dict = []
    for act in acts:
        n, h = act.shape

        mean = np.mean(act)
        std = np.sqrt(np.mean((act-mean) ** 2))
        saturated = np.mean(np.abs(act) > threshold) * 100

        dead = np.arange(h)[(np.abs(act) > threshold).all(axis=0)]
        lst_dict.append({
            'mean': round(mean.tolist(), 4),
            'std': round(std.tolist(), 4),
            'saturated': round(saturated.tolist(), 2),
            'dead': dead.tolist()
        })

    return lst_dict
