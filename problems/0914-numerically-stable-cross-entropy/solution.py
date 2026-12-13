import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    
    softmax = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return  -torch.mean(torch.gather(softmax, 1, targets.reshape(-1, 1)))
