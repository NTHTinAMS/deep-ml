import numpy as np


def update_ratios(params, grads, lr, low=-4.0, high=-2.0):
    """For every 2-D parameter: {"index", "ratio" = log10(std(lr * grad) / std(param)), "status"}."""
    lst_dict = []
    for idx in range(len(params)):
        if len(params[idx].shape) == 1:
            continue
        
        param, grad = params[idx], grads[idx]
        if np.std(param) == 0:
            lst_dict.append({
                'index': idx, 
                'ratio': None,
                'status': "undefined"
            })
            continue
        
        # print(np.std(lr*grad) / np.std(param))
        ratio = np.log10(np.std(lr*grad) / np.std(param))
        if low <= ratio <= high:
            status = 'ok'
        elif ratio <= low:
            status = 'slow'
        else:
            status = 'fast'
        
        lst_dict.append({
            'index': idx, 
            'ratio': round(ratio, 3),
            'status': status
        })
    
    return lst_dict


def lr_multiplier(ratios, target=-3.0):
    """The factor to multiply the learning rate by so the median ratio lands on target."""
    ratios_not_none = np.array([r for r in ratios if r is not None])
    mr = np.median(ratios_not_none)

    factor = 10 ** (target-mr)
    return round(factor, 3)
