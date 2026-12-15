import numpy as np

def softmax(x):
    x_maxes = x.max()
    return np.exp(x-x_maxes) / np.sum(np.exp(x-x_maxes))

def listen(query, keys, position):
    # query: what the word at `position` is looking for
    # keys: one row per word of the sentence, what each word is
    # position: which word is reading (0 = the first word)
    # return one share per word, future words included
    n = len(keys)
    query = np.array(query)
    keys = np.array(keys)
    position = np.array(position)

    attention = query @ keys.T
    new_attention = np.where(np.arange(n) <= position, attention, -1e10)
    
    return softmax(new_attention)
