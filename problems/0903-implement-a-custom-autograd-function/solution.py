import torch

class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # TODO: save anything backward will need, then return the ReLU output
        ctx.save_for_backward(x)
        return torch.maximum(torch.tensor(0.0), x)

    @staticmethod
    def backward(ctx, grad_output):
        # TODO: return dL/dx using the saved tensors and grad_output
        grad_x = (ctx.saved_tensors[0] > 0).float()
        return grad_output * grad_x
