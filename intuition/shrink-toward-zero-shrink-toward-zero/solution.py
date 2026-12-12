import numpy as np 
def sigmoid(x):
    return 2 / (1 + np.exp(-x))

def careful_slope(xs, ys, caution):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # caution >= 0: how much to distrust a slope built on little evidence
    # return the slope of the line y = slope * x
    cross = 0.0
    sumsq = 0.0
    for i in range(len(xs)):
        cross += xs[i] * ys[i]
        sumsq += xs[i] ** 2

    if sumsq == 0:
        return 0
    
    slope = (cross) / (sumsq + caution)
    return slope
