import numpy as np
def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here
    x0 = np.float64(x0)
    for i in range(steps):
        grad = 2 * a * x0 + b
        x0 = x0 - lr * grad
    return x0