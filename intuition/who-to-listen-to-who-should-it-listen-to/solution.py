import numpy as np

def softmax(x):
    return np.exp(x) / np.sum(np.exp(x))

def listen(query, keys):
    # query: what "it" is looking for, [animal, place]
    # keys: one row per word, what each word is, [animal, place]
    # return one share per word: how much "it" listens to it
    query = np.array(query)
    keys = np.array(keys)
    score = keys @ query
    return softmax(score)
