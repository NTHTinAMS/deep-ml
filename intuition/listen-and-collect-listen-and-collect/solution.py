import numpy as np

def softmax(x):
    
    x_max = x.max()
    return np.exp(x-x_max) / (np.sum(np.exp(x-x_max)))

def attend(query, keys, values):
    # query: what "it" is looking for
    # keys: one row per word, what each word is
    # values: one row per word, what each word says
    # return one row: what "it" collects
    query = np.array(query).astype(float)
    keys = np.array(keys).astype(float)
    values = np.array(values)
    keys /= np.sqrt(len(query))
    probs = softmax(keys @ query)
    return values.T @ probs
