import numpy as np
import matplotlib.pyplot as plt

# Perceptron Utility Functions


def summation_unit(weights, inputs):
    """Computes the weighted sum of inputs."""
    return np.dot(weights, inputs)

# Step Activation Function
def step_activation(x):
    """Step activation function. Returns 1 if x >= 0, else 0"""
    return 1 if x >= 0 else 0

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
            
            error = calculate_error(targets[i], predicted_output)
            total_error += error ** 2
            
            # Update rule
            weights = weights + learning_rate * error * inputs[i]
        
        errors_per_epoch.append(total_error)

        # Convergence condition
        if total_error <= tolerance:
            break

    return weights, errors_per_epoch, epoch+1


# Main Program (A4 Implementation)
if __name__ == "__main__":
    # Define AND gate dataset with bias
    training_inputs = np.array([
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1]
    ])
    targets = np.array([0, 0, 0, 1])  # AND gate outputs

    # Initial weights
    initial_weights = np.array([10, 0.2, -0.75])  

    # Learning rates to test
    learning_rates = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]

    # Dictionary to store results
    convergence_results = {}

    for alpha in learning_rates:
        final_weights, errors, epochs = train_perceptron(
            training_inputs, targets,
            step_activation,
            initial_weights.copy(),
            learning_rate=alpha
        )
        convergence_results[alpha] = epochs
        print(f"Learning Rate {alpha} -> Converged in {epochs} epochs. Final Weights: {final_weights}")

    # Plot learning rate vs epochs
    plt.figure(figsize=(8,5))
    plt.plot(list(convergence_results.keys()), list(convergence_results.values()), marker='o')
    plt.xlabel("Learning Rate (α)")
    plt.ylabel("Epochs to Converge")
    plt.title("Effect of Learning Rate on Convergence (A4)")
    plt.grid(True)
    plt.show()
