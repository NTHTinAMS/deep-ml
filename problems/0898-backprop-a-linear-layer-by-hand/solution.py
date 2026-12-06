import torch

def linear_backward(grad_output, x, W):
    # TODO: return (grad_input, grad_W, grad_b) for y = x @ W.T + b
    grad_output = torch.tensor(grad_output)
    x = torch.tensor(x)
    W = torch.tensor(W)

    grad_input = grad_output @ W
    grad_W = grad_output.T @ x 
    grad_b = grad_output.T.sum(axis=1)

    return grad_input, grad_W, grad_b
