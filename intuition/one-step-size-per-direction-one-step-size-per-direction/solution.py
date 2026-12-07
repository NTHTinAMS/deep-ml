import math

def steps(slopes_seen, step_size):
    # slopes_seen: one list per direction, every slope felt so far
    # step_size: the biggest step you'd ever take
    # return the step to take now in each direction
    steps = []
    for s in slopes_seen:
        avg = sum(s) / len(s)
        sz = math.sqrt(sum(g*g for g in s) / len(s))
        steps.append(-step_size * avg / sz)

    return steps
