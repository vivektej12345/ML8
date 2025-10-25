from sklearn.neural_network import MLPClassifier
import numpy as np

if __name__ == "__main__":
    # AND gate dataset
    X_and = np.array([[0,0],[0,1],[1,0],[1,1]])
    y_and = np.array([0,0,0,1])

    # XOR gate dataset
    X_xor = np.array([[0,0],[0,1],[1,0],[1,1]])
    y_xor = np.array([0,1,1,0])

    # AND Gate MLP
    mlp_and = MLPClassifier(hidden_layer_sizes=(2,), activation='logistic', learning_rate_init=0.05, max_iter=1000)
    mlp_and.fit(X_and, y_and)
    preds_and = mlp_and.predict(X_and)

    print("---- A11: MLPClassifier (AND Gate) ----")
    print("Predictions:", preds_and)

    # XOR Gate MLP
    mlp_xor = MLPClassifier(hidden_layer_sizes=(2,), activation='logistic', learning_rate_init=0.05, max_iter=1000)
    mlp_xor.fit(X_xor, y_xor)
    preds_xor = mlp_xor.predict(X_xor)

    print("\n---- A11: MLPClassifier (XOR Gate) ----")
    print("Predictions:", preds_xor)
