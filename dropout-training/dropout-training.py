import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x = np.asarray(x)
    if rng is not None:
        mask = rng.random(x.shape)
    else:
        mask = np.random.random(x.shape)
    mask_after = np.where(mask < p, 0, 1 / (1 - p))
    x = x * mask_after
    return (x, mask_after)
    