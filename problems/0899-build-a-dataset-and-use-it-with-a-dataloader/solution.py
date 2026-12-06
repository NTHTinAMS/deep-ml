import torch
from torch.utils.data import Dataset

class TensorPairDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        # TODO: store X and y on the instance
        pass

    def __len__(self):
        # TODO: return the number of samples
        return len(y)

    def __getitem__(self, idx):
        # TODO: return the (x, y) pair at idx
        return (X[idx], y[idx])
