import torch

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10) -> torch.Tensor:
    
    # Your code here
    m, v = torch.Tensor([0.0]), torch.Tensor([0.0])
    beta1 = torch.Tensor([beta1])
    beta2 = torch.Tensor([beta2])
    epsilon = torch.Tensor([epsilon])
    learning_rate = torch.Tensor([learning_rate])
    x = torch.Tensor(x0)


    for t in range(num_iterations):
        g = grad(x)
        m = beta1 * m + (1-beta1) * g 
        v = beta2 * v + (1-beta2) * g * g 
        m_hat = m / (1 - beta1**(t+1))
        v_hat = v / (1 - beta2**(t+1))

        x -= learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
    return x
