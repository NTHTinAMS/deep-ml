import torch

def adamw_update(w: torch.Tensor, g: torch.Tensor, m: torch.Tensor, v: torch.Tensor, t: int, lr: float, beta1: float, beta2: float, epsilon: float, weight_decay: float) -> tuple:
   
  
    # Your code here
    m_new = beta1 * m + (1-beta1) * g 
    v_new = beta2 * v + (1-beta2) * g * g 
    m_hat = m_new / (1 - beta1**t)
    v_hat = v_new / (1 - beta2**t)

    w_new = w - lr * (m_hat / (torch.sqrt(v_hat) + epsilon) + weight_decay * w)

    return w_new, m_new, v_new