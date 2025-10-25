import numpy as np


# Utility Functions
def sigmoid(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative of sigmoid"""
    return x * (1 - x)  # here x is already sigmoid(x)

# Backpropagation Training
def train_backprop(X, y, hidden_neurons=2, lr=0.05, max_epochs=1000, tolerance=0.002):
    np.random.seed(42)  # reproducibility

    n_inputs = X.shape[1]
    n_outputs = y.shape[1]

    # Initialize weights randomly
    W_input_hidden = np.random.uniform(-1, 1, (n_inputs, hidden_neurons))
    W_hidden_output = np.random.uniform(-1, 1, (hidden_neurons, n_outputs))

    errors_per_epoch = []

    for epoch in range(max_epochs):
        # Forward Pass
        hidden_input = np.dot(X, W_input_hidden)
        hidden_output = sigmoid(hidden_input)

        final_input = np.dot(hidden_output, W_hidden_output)
        final_output = sigmoid(final_input)

        # Error calculation
        error = y - final_output
        SSE = np.sum(error**2)
        errors_per_epoch.append(SSE)

        if SSE <= tolerance:
            break

        # Backpropagation
        d_output = error * sigmoid_derivative(final_output)
        d_hidden = np.dot(d_output, W_hidden_output.T) * sigmoid_derivative(hidden_output)

        # Weight updates
        W_hidden_output += lr * np.dot(hidden_output.T, d_output)
        W_input_hidden += lr * np.dot(X.T, d_hidden)

    return W_input_hidden, W_hidden_output, errors_per_epoch, epoch+1, final_output


# Main Program (A8 Implementation)
if __name__ == "__main__":
    # AND gate dataset
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([[0],[0],[0],[1]])  # outputs reshaped as column

    W_in_hidden, W_hidden_out, errors, epochs, outputs = train_backprop(X, y)

    print("---- A8: Backpropagation on AND Gate ----")
    print(f"Converged in {epochs} epochs")
    print("Final Predictions:", np.round(outputs.flatten(),2))
