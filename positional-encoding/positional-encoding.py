import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    # Each token belonging to the sequence needs its own positional encoding vector which will have the length of the model dimension
    op = np.zeros((seq_len, d_model), dtype=np.float64)
    
    # For each row(token) of the sequence we will have a 1D vector
    for pos in range(seq_len):
        for i in range(d_model):
            denom = base ** ((2 * (i // 2)) / d_model)
            if i % 2 == 0:
                op[pos, i] = np.sin(pos / denom)
            else:
                op[pos, i] = np.cos(pos / denom)

    return op