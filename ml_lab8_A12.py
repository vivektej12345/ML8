import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

#  Functions 

def load_dataset(file_path: str):
    """
    Load the cardiovascular disease dataset from CSV.
    """
    dataset = pd.read_csv(file_path)
    return dataset

def preprocess_dataset(dataset: pd.DataFrame, target_column: str):
    """
    Preprocess dataset by separating features and target,
    standardizing feature values.
    """
    X = dataset.drop(columns=[target_column]).values
    y = dataset[target_column].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y

def split_dataset(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42):
    """
    Split dataset into train and test sets.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def train_mlp_classifier(X_train: np.ndarray, y_train: np.ndarray, hidden_layers=(50,), learning_rate=0.001, max_iter=500):
    """
    Train an MLP classifier on given training data.
    """
    mlp = MLPClassifier(hidden_layer_sizes=hidden_layers,
                        activation='relu',
                        learning_rate_init=learning_rate,
                        max_iter=max_iter,
                        random_state=42)
    mlp.fit(X_train, y_train)
    return mlp

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray):
    """
    Evaluate the trained MLP model on test data.
    Returns accuracy and classification report.
    """
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    return acc, report

#  Main Program 

if __name__ == "__main__":
    # Step 1: Load dataset
    dataset = load_dataset("Cardiovascular_Disease_Dataset.csv")
    
    # Step 2: Preprocess dataset
    # Replace 'target' with actual column name of label in your dataset
    X, y = preprocess_dataset(dataset, target_column="target")
    
    # Step 3: Split dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    
    # Step 4: Train MLP Classifier
    mlp_model = train_mlp_classifier(X_train, y_train, hidden_layers=(100,), learning_rate=0.01, max_iter=1000)
    
    # Step 5: Evaluate model
    accuracy, report = evaluate_model(mlp_model, X_test, y_test)
    
    # Step 6: Print results
    print("---- A12: MLPClassifier on Project Dataset ----")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n", report)
