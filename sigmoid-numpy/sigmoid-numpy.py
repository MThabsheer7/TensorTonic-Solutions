import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    def get_sigmoid(n):
        return 1 / (1 + np.exp(-n))
    x = np.asarray(x, dtype=float)
    # if isinstance(x, (int, float)):
    #     return get_sigmoid(x)
    
    return get_sigmoid(x)