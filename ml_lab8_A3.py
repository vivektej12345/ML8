## Compare the iterations taken to converge against each of the activation functions. Keep the learning rate same as A1.
##Bi-Polar Step function
##Sigmoid function
#ReLU function


import numpy as np
import matplotlib.pyplot as plt


# Perceptron Utility Functions

def summation_unit(weights, inputs):
    
    return np.dot(weights, inputs)

#  Activation Functions 

def bipolar_step_activation(x):
    
    return 1 if x >= 0 else -1

def sigmoid_activation(x):
   
    return 1 / (1 + np.exp(-x))

def relu_activation(x):
    
    return max(0, x)

# Error Calculation 

def calculate_error(expected_output, predicted_output):
   
    return expected_output - predicted_output

# Training Function 

def train_perceptron(inputs, targets, activation_fn, weights, learning_rate=0.05, max_epochs=1000, tolerance=0.002):
  
    errors_per_epoch = []
    num_samples = len(inputs)

    for epoch in range(max_epochs):
        total_error = 0
        
        for i in range(num_samples):
            net_input = summation_unit(weights, inputs[i])
            predicted_output = activation_fn(net_input)
            
            # For sigmoid and ReLU outputs are continuous, 
            # for comparison, threshold them if needed
            if activation_fn == sigmoid_activation:
                predicted_output = 1 if predicted_output >= 0.5 else 0
            elif activation_fn == relu_activation:
                predicted_output = 1 if predicted_output > 0 else 0
            
            error = calculate_error(targets[i], predicted_output)
            total_error += error ** 2
            
            # Weight update rule: w = w + α * error * x
            weights = weights + learning_rate * error * inputs[i]
        
        errors_per_epoch.append(total_error)

        # Convergence condition
        if total_error <= tolerance:
            break

    return weights, errors_per_epoch, epoch+1


# Main Program (A3 Implementation)
if __name__ == "__main__":
    # Define AND gate dataset with bias
    # Each input sample has [bias, x1, x2]
    training_inputs = np.array([
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1]
    ])
    targets = np.array([0, 0, 0, 1])  # AND gate outputs

    # Initial weights
    initial_weights = np.array([10, 0.2, -0.75])  

    # Learning rate
    alpha = 0.05

    # Train with different activation functions
    activations = {
        "Bipolar Step": bipolar_step_activation,
        "Sigmoid": sigmoid_activation,
        "ReLU": relu_activation
    }

    results = {}

    for name, fn in activations.items():
        final_weights, errors, epochs = train_perceptron(
            training_inputs, targets, fn,
            initial_weights.copy(), learning_rate=alpha
        )
        results[name] = (final_weights, errors, epochs)
        print(f"{name} Activation -> Converged in {epochs} epochs. Final Weights: {final_weights}")

    # Plot errors for comparison
    plt.figure(figsize=(8,5))
    for name, (w, errors, e) in results.items():
        plt.plot(errors, label=f"{name} ({e} epochs)")
    
    plt.xlabel("Epochs")
    plt.ylabel("Sum of Squared Errors")
    plt.title("Convergence of Different Activation Functions (A3)")
    plt.legend()
    plt.grid(True)
    plt.show()
