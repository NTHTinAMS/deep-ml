import math
import torch

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    # TODO: return a (seq_len, d_model) tensor of sinusoidal positional encodings
    coef = torch.tensor([10000])
    i = torch.arange(0, d_model//2)
    p = torch.arange(0, seq_len)
    PE = torch.zeros((seq_len, d_model))
    # print(PE[:, i*2 ])
    # print(torch.sin(p[:, None] / torch.exp(-torch.log(coef) * 2*i/d_model)))
    PE[:, i*2] = torch.sin(p[:, None] / torch.exp(-torch.log(coef) * 2*i/d_model))
    PE[:, i*2 + 1] = torch.cos(p[:, None] / torch.exp(-torch.log(coef) * 2*i/d_model))
    return PE