import numpy as np

def step(grad, lr):
    # grad: this batch's gradient, [for w1, for w2] (a numpy array); it points uphill. Ordinary ones are 2.5 to 5 long
    # lr: the learning rate, 0.1
    # return the update to add to the weights, [change to w1, change to w2]
    step = -lr * grad 
    if np.linalg.norm(grad) > 5:
        step /= np.linalg.norm(grad) / 5
    return step
