import numpy as np

def drop(activations, kept, keep_chance):
    # activations: what each unit would pass on
    # kept: this time's coin flips, 1 = showed up, 0 = didn't
    # keep_chance: the chance each unit shows up
    # return what the layer passes on this time, one number per unit
    activations = np.array(activations)
    kept = np.array(kept)

    
    # kept *= mask
    
    return activations * kept  / keep_chance
