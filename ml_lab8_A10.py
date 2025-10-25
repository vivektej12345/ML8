import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def train_backprop_multi_output(X, y, hidden_neurons=2, lr=0.05, max_epochs=1000, tolerance=0.002):
    np.random.seed(42)
    n_inputs = X.shape[1]
    n_outputs = y.shape[1]

    W_input_hidden = np.random.uniform(-1, 1, (n_inputs, hidden_neurons))
    W_hidden_output = np.random.uniform(-1, 1, (hidden_neurons, n_outputs))

    errors_per_epoch = []

    for epoch in range(max_epochs):
        # Forward pass
        hidden_output = sigmoid(np.dot(X, W_input_hidden))
        final_output = sigmoid(np.dot(hidden_output, W_hidden_output))

        # Error
        error = y - final_output
        SSE = np.sum(error**2)
        errors_per_epoch.append(SSE)
        if SSE <= tolerance:
            break

        # Backpropagation
        d_output = error * sigmoid_derivative(final_output)
        d_hidden = np.dot(d_output, W_hidden_output.T) * sigmoid_derivative(hidden_output)

        # Update weights
        W_hidden_output += lr * np.dot(hidden_output.T, d_output)
        W_input_hidden += lr * np.dot(X.T, d_hidden)

    return W_input_hidden, W_hidden_output, errors_per_epoch, epoch+1, final_output

if __name__ == "__main__":
    # AND gate dataset
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    # Map 0 -> [1,0], 1 -> [0,1]
    y = np.array([[1,0],[1,0],[1,0],[0,1]])

    W_in_hidden, W_hidden_out, errors, epochs, outputs = train_backprop_multi_output(X, y)

    print("---- A10: Two-Output Node Perceptron (AND Gate) ----")
    print(f"Converged in {epochs} epochs")
    print("Final Predictions (rounded):\n", np.round(outputs,2))
