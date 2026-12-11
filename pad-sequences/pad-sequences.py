import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    # My first try
    # if not seqs:
    #     return np.empty((0, 0), dtype=int)
    # max_sequence_len = max([len(seq) for seq in seqs])
    # output = []
    # for seq in seqs:
    #     li = []
    #     seq_len = len(seq)

    #     if max_len is not None:
    #         if seq_len < max_len:
    #             li = seq + [pad_value] * (max_len - seq_len)
    #         if seq_len >= max_len:
    #             li = seq[:max_len]
    #     else:
    #         li = seq + [pad_value] * (max_sequence_len - seq_len) if max_sequence_len != seq_len else seq

    #     output.append(li)
        
    # return np.asarray(output)

    # After checking optimized version
    if not seqs:
        return np.empty((0, 0), dtype=int)

    L = max_len if max_len is not None else max(map(len, seqs))
    output = np.full((len(seqs), L), pad_value, dtype=int)
    for i, seq in enumerate(seqs):
        trunc = seq[:L]
        output[i, :len(trunc)] = trunc
    return output