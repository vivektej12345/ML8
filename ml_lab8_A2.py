# LAB 08 - A2: Perceptron for AND Gate
# Step Activation, Epoch vs Error Plot


import numpy as np
import matplotlib.pyplot as plt

#  Step Activation Function
def step_activation(x):
    """Step activation function"""
    return np.where(x >= 0, 1, 0)


#  Summation Function
def net_input(X, weights):
    """
    Calculates net input for each sample.
    net_input = Σ (w_i * x_i)
    """
    return np.dot(X, weights)


# Error Function
def calculate_error(y_true, y_pred):
    """
    Sum of Squared Error (SSE)
    """
    return np.mean((y_true - y_pred) ** 2)


#  Perceptron Trainer for AND Gate
def train_perceptron_and_gate(X, y, weights, learning_rate=0.05, max_epochs=1000, convergence_error=0.002):
    """
    Trains a perceptron using step activation for AND gate.
    """
    errors_per_epoch = []

    for epoch in range(max_epochs):
        net = net_input(X, weights)
        y_pred = step_activation(net)

        error = calculate_error(y, y_pred)
        errors_per_epoch.append(error)

        if error <= convergence_error:
            break

        # Weight update rule: w = w + α * (y - y_pred) * x
        for i in range(X.shape[0]):
            weights += learning_rate * (y[i] - y_pred[i]) * X[i]

    return weights, errors_per_epoch, epoch + 1


# Main Program
if __name__ == "__main__":
    # AND Gate Truth Table (with bias as x0 = 1)
    X = np.array([
        [1, 0, 0],   # Bias + A=0 B=0
        [1, 0, 1],   # Bias + A=0 B=1
        [1, 1, 0],   # Bias + A=1 B=0
        [1, 1, 1]    # Bias + A=1 B=1
    ])
    y = np.array([0, 0, 0, 1])

    # Initial weights as per question
    weights = np.array([10.0, 0.2, -0.75])   # [W0, W1, W2]
    learning_rate = 0.05

    # Train perceptron
    final_weights, error_list, epochs = train_perceptron_and_gate(X, y, weights, learning_rate)

    # Results
    print(f"A2: Final Weights = {final_weights}")
    print(f"A2: Epochs to Converge = {epochs}")
    print(f"A2: Final Error = {error_list[-1]:.4f}")

    # Plot Error vs Epoch
    plt.figure(figsize=(8,5))
    plt.plot(error_list, marker='o')
    plt.title("A2: Epoch vs Error for AND Gate")
    plt.xlabel("Epoch")
    plt.ylabel("Sum of Squared Error")
    plt.grid(True)
    plt.show()
