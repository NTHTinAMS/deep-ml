import numpy as np



def position_tag(position, length):
    # position: where the word is (0 = the first word)
    # length: how many words the sentence has
    # return a list of numbers (at most 16) to add to that word
    
    ans = []
    for i in range(8):
        freq = position / 10000**(i/8)
        ans.append(np.cos(freq))
        ans.append(np.sin(freq))

    return ans
