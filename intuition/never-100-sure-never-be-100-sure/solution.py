import numpy as np

def target(correct, classes, doubt):
    # correct: the right class's number (0 is the first)
    # classes: how many classes there are
    # doubt: 0 to 1, how much of your belief to spread around
    # return the chance to train toward for each class
    mean = 1 / classes * doubt
    res = np.where(np.arange(classes) == correct, 1 - doubt + mean, mean)
    return res
    
