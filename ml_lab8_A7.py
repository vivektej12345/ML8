import numpy as np


# Sigmoid Perceptron Functions
def summation_unit(weights, inputs):
    return np.dot(weights, inputs)

def sigmoid_activation(x):
    return 1 / (1 + np.exp(-x))

def calculate_error(expected_output, predicted_output):
    return expected_output - predicted_output

def train_perceptron(inputs, targets, activation_fn, weights, learning_rate=0.1, max_epochs=1000, tolerance=0.002):
    errors_per_epoch = []
    num_samples = len(inputs)

    for epoch in range(max_epochs):
        total_error = 0

        for i in range(num_samples):
            net_input = summation_unit(weights, inputs[i])
            predicted_output = activation_fn(net_input)

            classified_output = 1 if predicted_output >= 0.5 else 0
            error = calculate_error(targets[i], classified_output)
            total_error += error ** 2

            weights = weights + learning_rate * error * inputs[i]

        errors_per_epoch.append(total_error)

        if total_error <= tolerance:
            break

    return weights, errors_per_epoch, epoch+1



# Main Program (A7 Implementation)
if __name__ == "__main__":
    # Customer dataset (bias + features)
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
    targets = np.array([1,1,1,0,1,0,1,1,0,0])

    
    # Part 1: Train using Perceptron
    np.random.seed(42)
    initial_weights = np.random.uniform(-1, 1, training_inputs.shape[1])

    final_weights, errors, epochs = train_perceptron(
        training_inputs, targets,
        sigmoid_activation,
        initial_weights.copy(),
        learning_rate=0.1
    )

    print("---- Perceptron Learning ----")
    print(f"Final Weights: {final_weights}")
    print(f"Converged in {epochs} epochs")

    # Predictions with Perceptron
    predictions_perceptron = []
    for x in training_inputs:
        net_input = np.dot(final_weights, x)
        predictions_perceptron.append(1 if sigmoid_activation(net_input) >= 0.5 else 0)
    print("Predictions (Perceptron):", predictions_perceptron)


    # Part 2: Matrix Pseudo-inverse
    pseudo_inverse = np.linalg.pinv(training_inputs)
    weights_pinv = np.dot(pseudo_inverse, targets)

    print("\n---- Pseudo-inverse Solution ----")
    print(f"Weights (Pseudo-inverse): {weights_pinv}")

    # Predictions with Pseudo-inverse
    predictions_pinv = []
    for x in training_inputs:
        net_input = np.dot(weights_pinv, x)
        predictions_pinv.append(1 if net_input >= 0.5 else 0)  # threshold at 0.5
    print("Predictions (Pseudo-inverse):", predictions_pinv)
