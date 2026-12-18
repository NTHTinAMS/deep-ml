def merge_once(tokens):
    # tokens: a list of symbols, like ["h", "u", "g", "_", "p", "u", "g"]
    # glue ONE kind of neighbour pair into a new symbol, everywhere it fits
    # return the new list of symbols
    if len(tokens) == 1:
        return tokens
    
    best = tokens.copy()
    for idx in range(len(tokens)-1):
        s = tokens[idx] + tokens[idx+1]
        i = 0
        ans = []
        while i < len(tokens)-1:
            if tokens[i] + tokens[i+1] == s:
                ans.append(s)
                i += 2
            else:
                ans.append(tokens[i])
                i += 1
        if i == len(tokens)-1:
            ans.append(tokens[i])
        if len(ans) < len(best):
            best = ans.copy()
            
    return best
        

