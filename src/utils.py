import os
import json
import pickle
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

import config
from models import MLPModel

def save_results_to_json(results, output_file):
    """
    Saves model results to a JSON file.

    :param results: Dictionary of results {model: metrics}
    :param output_file: Path to the JSON file
    """
    print(f"Saving results to {output_file}...")
    with open(output_file, mode="w") as file:
        json.dump(results, file, indent=4)
    print("Results saved successfully!")


##########################################
# PyTorch Training function
##########################################
def train_pytorch_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray, epochs: int = 10, batch_size: int = 32):
    
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                            torch.tensor(y_train, dtype=torch.long))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    device = torch.device(config.DEVICE)
    model = model.to(device)

    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_pred_prob = model(val_tensor).cpu().numpy()
        y_pred = y_pred_prob.argmax(axis=1)
    return y_pred, y_pred_prob


def load_and_evaluate_model(model_name, model_path, X_test, y_test):
    """
    Loads a saved model and evaluates its performance on the test dataset.

    :param model_name: Model name (LogisticRegression, RandomForest, MLP)
    :param model_path: Path to the directory containing saved models for the folds
    :param X_test: Test set features
    :param y_test: Test set target
    :return: Dictionary with performance metrics (mean and standard deviation)
    """
    print(f"\nLoading and evaluating model {model_name}...")
    fold_files = [
        os.path.join(model_path, f) for f in os.listdir(model_path)
        if f.startswith(model_name)
    ]
    metrics_per_fold = []
    
    for fold_idx, fold_file in enumerate(fold_files):
        if fold_file.endswith(".pkl"):  # Scikit-learn
            with open(fold_file, "rb") as f:
                model = pickle.load(f)
            y_pred_prob = model.predict_proba(X_test)
            y_pred = model.predict(X_test)
        elif fold_file.endswith(".pt"):  #  PyTorch
            model = MLPModel(input_size=X_test.shape[1], hidden_size=64, output_size=2)
            model.load_state_dict(torch.load(fold_file))
            model.eval()
            with torch.no_grad():
                y_pred_prob = model(torch.tensor(X_test, dtype=torch.float32)).numpy()
                y_pred = y_pred_prob.argmax(axis=1)
        else:
            raise ValueError(f"File not correct: {fold_file}")

        fold_metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average='macro'),
            "recall": recall_score(y_test, y_pred, average='macro'),
            "f1_score": f1_score(y_test, y_pred, average='macro'),
            "roc_auc": roc_auc_score(y_test, y_pred_prob[:, 1]),
        }
        metrics_per_fold.append(fold_metrics)
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nMetrics (fold {fold_idx + 1}): {fold_metrics}")
        print(f"\nConfusion Matrics:\n {cm}")

    fold_metrics_lists = {}
    fold_mean_std = {}
    for metric in metrics_per_fold[0].keys():
        values = [fold[metric] for fold in metrics_per_fold]
        fold_metrics_lists[metric] = values
        fold_mean_std[metric] = [float(np.mean(values)), float(np.std(values))]

    print(f"\nSummary metrics for {model_name}:")
    for metric, (mean_val, std_val) in fold_mean_std.items():
        print(f"{metric}: {mean_val:.4f} ± {std_val:.4f}")

    results = {
        "fold_metrics": fold_metrics_lists,
        "fold_mean_std": fold_mean_std
    }
    return results
