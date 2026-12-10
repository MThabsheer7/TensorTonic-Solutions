import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    # Steps in training
    # Forward pass
    # Calculate loss
    # Get the gradient descent
    # Update weights with gradient descents to minimize the loss
    # Loop until max steps

    # Initialize weights and bias, weights will have same rows as columns in the input array
    n_samples, n_features = X.shape
    W = np.zeros(n_features)
    b = 0.0

    # The training loop
    for step in range(steps):
        # 1. Forward pass
        z = X @ W + b
        y_hat = _sigmoid(z)

        # 2. Calculate loss
        loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

        # 3. Compute gradients
        error = y_hat - y
        dW = (X.T @ (y_hat - y)) / len(y)
        db = np.mean(y_hat - y)

        # 4. Update weights and bias
        W -= lr * dW
        b -= lr * db

    return (W, b)