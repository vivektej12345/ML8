# LAB 08 - A1: Summation, Activation & Error

import numpy as np

#  Summation Unit
def summation_unit(inputs, weights):
    """
    Computes the net input for a perceptron.
    net_input = Σ (w_i * x_i)
    """
    return np.dot(inputs, weights)



#  Activation Functions


def step_activation(x):
    """Step function"""
    return np.where(x >= 0, 1, 0)

def bipolar_step_activation(x):
    """Bipolar step function"""
    return np.where(x >= 0, 1, -1)

def sigmoid_activation(x):
    """Sigmoid function"""
    return 1 / (1 + np.exp(-x))

def tanh_activation(x):
    """Hyperbolic Tangent function"""
    return np.tanh(x)

def relu_activation(x):
    """ReLU function"""
    return np.maximum(0, x)

def leaky_relu_activation(x, alpha=0.01):
    """Leaky ReLU function"""
    return np.where(x >= 0, x, alpha * x)


#  Comparator Unit (Error)
def calculate_error(y_true, y_pred):
    """
    Calculates Sum of Squared Errors (SSE)
    Error = mean((y_true - y_pred)^2)
    """
    return np.mean((y_true - y_pred)**2)


#  Main Program (Testing)

if __name__ == "__main__":
    # Example inputs
    X = np.array([1, 0.5, -0.2])        # including bias as x0 = 1
    W = np.array([0.5, 0.3, -0.7])
    target = np.array([1])

    # Test Summation
    net = summation_unit(X, W)
    print(f"A1: Net input = {net}")

    # Test Activation functions
    print("A1: Step =", step_activation(net))
    print("A1: Bipolar Step =", bipolar_step_activation(net))
    print("A1: Sigmoid =", sigmoid_activation(net))
    print("A1: Tanh =", tanh_activation(net))
    print("A1: ReLU =", relu_activation(net))
    print("A1: Leaky ReLU =", leaky_relu_activation(net))

    # Test Error comparator
    y_pred = np.array([sigmoid_activation(net)])
    error = calculate_error(target, y_pred)
    print(f"A1: Error = {error:.4f}")
