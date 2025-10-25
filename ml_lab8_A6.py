import numpy as np
import matplotlib.pyplot as plt


# Perceptron Utility Functions

def summation_unit(weights, inputs):
    """Computes the weighted sum of inputs."""
    return np.dot(weights, inputs)

def sigmoid_activation(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def calculate_error(expected_output, predicted_output):
    """Calculates error as difference between expected and predicted values"""
    return expected_output - predicted_output

# Training function
def train_perceptron(inputs, targets, activation_fn, weights, learning_rate=0.05, max_epochs=1000, tolerance=0.002):
    errors_per_epoch = []
    num_samples = len(inputs)

    for epoch in range(max_epochs):
        total_error = 0

        for i in range(num_samples):
            net_input = summation_unit(weights, inputs[i])
            predicted_output = activation_fn(net_input)

            # For sigmoid: threshold at 0.5 for classification
            classified_output = 1 if predicted_output >= 0.5 else 0

            error = calculate_error(targets[i], classified_output)
            total_error += error ** 2

            # Weight update rule
            weights = weights + learning_rate * error * inputs[i]

        errors_per_epoch.append(total_error)

        if total_error <= tolerance:
            break

    return weights, errors_per_epoch, epoch+1


# Main Program (A6 Implementation)
if __name__ == "__main__":
    # Customer dataset (with bias as first feature = 1)
    training_inputs = np.array([
        [1, 20, 6, 2, 386],  # Yes
        [1, 16, 3, 6, 289],  # Yes
        [1, 27, 6, 2, 393],  # Yes
        [1, 19, 1, 2, 110],  # No
        [1, 24, 4, 2, 280],  # Yes
        [1, 22, 1, 5, 167],  # No
        [1, 15, 4, 2, 271],  # Yes
        [1, 18, 4, 2, 274],  # Yes
        [1, 21, 1, 4, 148],  # No
        [1, 16, 2, 4, 198]   # No
    ])

    # Targets (1 = Yes, 0 = No)
    targets = np.array([1,1,1,0,1,0,1,1,0,0])

    # Initialize weights (bias + 4 features = 5 inputs total)
    initial_weights = np.random.uniform(-1, 1, training_inputs.shape[1])

    # Train with sigmoid activation
    final_weights, errors, epochs = train_perceptron(
        training_inputs, targets,
        sigmoid_activation,
        initial_weights.copy(),
        learning_rate=0.1
    )

    print(f"Final Weights after training: {final_weights}")
    print(f"Converged in {epochs} epochs")

    # Plot error convergence
    plt.figure(figsize=(8,5))
    plt.plot(errors, label="Training Error")
    plt.xlabel("Epochs")
    plt.ylabel("Sum of Squared Errors")
    plt.title("Customer Data Classification with Perceptron (A6)")
    plt.legend()
    plt.grid(True)
    plt.show()
