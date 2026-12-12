import numpy as np

def normalize(batch):
    # batch: a list of examples, each a list of one layer's outputs
    # return the batch rescaled to a standard size, same shape
    mu = np.mean(batch, axis=1, keepdims=True)
    sigma = np.std(batch, axis=1, keepdims=True)
    return (batch - mu) / sigma
