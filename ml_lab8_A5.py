import numpy as np
import matplotlib.pyplot as plt

# Perceptron Utility Functions

def summation_unit(weights, inputs):
    """Computes the weighted sum of inputs."""
    return np.dot(weights, inputs)

# Activation Functions
def step_activation(x):
    """Step activation function. Returns 1 if x >= 0, else 0"""
    return 1 if x >= 0 else 0

def sigmoid_activation(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def relu_activation(x):
    """ReLU activation function"""
    return max(0, x)

def calculate_error(expected_output, predicted_output):
    """Calculates the error as difference between expected and predicted values."""
    return expected_output - predicted_output

# Training function
def train_perceptron(inputs, targets, activation_fn, weights, learning_rate=0.05, max_epochs=1000, tolerance=0.002):
    """
    Trains the perceptron using given activation function.
    """
    errors_per_epoch = []
    num_samples = len(inputs)

    for epoch in range(max_epochs):
        total_error = 0
        
        for i in range(num_samples):
            net_input = summation_unit(weights, inputs[i])
            predicted_output = activation_fn(net_input)

            # Adjust continuous outputs for classification
            if activation_fn == sigmoid_activation:
                predicted_output = 1 if predicted_output >= 0.5 else 0
            elif activation_fn == relu_activation:
                predicted_output = 1 if predicted_output > 0 else 0

            error = calculate_error(targets[i], predicted_output)
            total_error += error ** 2
            
            # Weight update rule
            weights = weights + learning_rate * error * inputs[i]
        
        errors_per_epoch.append(total_error)

        if total_error <= tolerance:
            break

    return weights, errors_per_epoch, epoch+1



# Main Program (A5 Implementation)
if __name__ == "__main__":
    # XOR gate dataset with bias
    training_inputs = np.array([
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1]
    ])
    targets = np.array([0, 1, 1, 0])  # XOR gate outputs

    # Initial weights
    initial_weights = np.array([10, 0.2, -0.75])  

    # Learning rate
    alpha = 0.05

    # Activations to test
    activations = {
        "Step": step_activation,
        "Sigmoid": sigmoid_activation,
        "ReLU": relu_activation
    }

    results = {}

    for name, fn in activations.items():
        final_weights, errors, epochs = train_perceptron(
            training_inputs, targets,
            fn,
            initial_weights.copy(),
            learning_rate=alpha
        )
        results[name] = (final_weights, errors, epochs)
        print(f"{name} Activation -> Converged in {epochs} epochs. Final Weights: {final_weights}")

    # Plot errors
    plt.figure(figsize=(8,5))
    for name, (w, errors, e) in results.items():
        plt.plot(errors, label=f"{name} ({e} epochs)")
    
    plt.xlabel("Epochs")
    plt.ylabel("Sum of Squared Errors")
    plt.title("XOR Gate Convergence with Different Activations (A5)")
    plt.legend()
    plt.grid(True)
    plt.show()
