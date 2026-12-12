import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    M = len(A)
    N = len(A[0])
    out = np.full((N, M), 0, dtype=int)
    for i in range(N):
        for j in range(M):
            out[i][j] = A[j][i]
    return out