def ngrams(tokens, n, bos=None, eos=None):
    """Return the list of n-gram tuples of tokens, with optional n-1 boundary markers."""
    if n < 1:
        raise ValueError("")
        
    padded = []

    if bos is not None:
        padded.extend([bos] * (n - 1))
    padded.extend(tokens)
    if eos is not None:
        padded.extend([eos] * (n - 1))
    
    return list(zip( *(padded[i:] for i in range(n) )))
