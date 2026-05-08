import os
import pickle
import numpy as np
import pandas as pd
import statistics
import torch

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from models import MLPModel
from utils import save_results_to_json

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

def format_metric(name, value):
    """Helper per formattare le metriche secondo le specifiche."""
    if name.lower() in ['accuracy', 'precision', 'recall']:
        return f"{value * 100:.2f}%"
    elif name.lower() == 'roc_auc':
        return f"{value:.3f}"
    else:
        return f"{value:.4f}"

def test_models_on_static_data(models_path, test_file, output_file):
    # Loading the test dataset
    df_test = pd.read_csv(test_file)
    print("Test dataset loading completed.")

    target_col = "D_fallite"
    col_exclusions = ["BvD_ID", target_col]
    feature_cols = [c for c in df_test.columns if c not in col_exclusions]

    X_test = df_test[feature_cols].values
    y_test = df_test[target_col].values

    unique, counts = np.unique(y_test, return_counts=True)
    print("Numbers of items per class:", dict(zip(unique, counts)))

    model_dirs = [d for d in os.listdir(models_path) if os.path.isdir(os.path.join(models_path, d))]
    all_results = {}

    for model_name in model_dirs:
        if model_name in ['LogisticRegression', 'RandomForest', 'MLP']:
            print(f"\n{'='*60}")
            print(f"Evaluating {model_name}")
            print(f"{'='*60}")

            current_model_path = os.path.join(models_path, model_name)
            
            # Cerca i file dei fold e li ordina
            fold_files = sorted([f for f in os.listdir(current_model_path) if f.startswith(f"{model_name}_fold")])
            
            scores = {
                'accuracy': [], 'precision': [], 'recall': [],
                'f1_score': [], 'roc_auc': []
            }

            for fold_file in fold_files:
                fold_full_path = os.path.join(current_model_path, fold_file)
                
                # Estrazione ID fold
                try:
                    fold_id = fold_file.split('_fold')[-1].split('.')[0]
                except:
                    fold_id = "?"

                try:
                    if fold_file.endswith('.pkl'):
                        with open(fold_full_path, 'rb') as f:
                            model = pickle.load(f)
                        y_pred = model.predict(X_test)
                        y_pred_prob = model.predict_proba(X_test)
                    
                    elif fold_file.endswith('.pt'):
                        model = MLPModel(input_size=X_test.shape[1], hidden_size=64, output_size=2)
                        model.load_state_dict(torch.load(fold_full_path, map_location='cpu'))
                        model.eval()
                        X_tensor = torch.FloatTensor(X_test)
                        with torch.no_grad():
                            outputs = model(X_tensor)
                            probabilities = torch.softmax(outputs, dim=1)
                            y_pred = torch.argmax(probabilities, dim=1).numpy()
                            y_pred_prob = probabilities.numpy()
                    else:
                        continue

                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
                    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
                    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
                    roc = roc_auc_score(y_test, y_pred_prob[:, 1])

                    scores['accuracy'].append(acc)
                    scores['precision'].append(prec)
                    scores['recall'].append(rec)
                    scores['f1_score'].append(f1)
                    scores['roc_auc'].append(roc)
                    
                    # Print analogous to training
                    print(f"  Fold {fold_id} => "
                          f"Acc: {format_metric('accuracy', acc)}, "
                          f"Prec: {format_metric('precision', prec)}, "
                          f"Rec: {format_metric('recall', rec)}, "
                          f"F1: {format_metric('f1_score', f1)}, "
                          f"ROC: {format_metric('roc_auc', roc)}")

                except Exception as e:
                    print(f"Error evaluating {fold_file}: {e}")
                    continue

            # Aggregazione e output
            formatted_results = {}
            print(f"\n*** Average metrics for {model_name} ***")
            if scores['accuracy']:
                for metric, values in scores.items():
                    mean_val = statistics.mean(values)
                    std_val = statistics.pstdev(values) if len(values) > 1 else 0.0
                    
                    f_mean = format_metric(metric, mean_val)
                    f_std = format_metric(metric, std_val)
                    
                    formatted_results[metric] = (f_mean, f_std)
                    print(f"  {metric.capitalize()}: {f_mean} ± {f_std}")
                
                all_results[model_name] = formatted_results
            else:
                print(f"No results for {model_name}")

    save_results_to_json(all_results, output_file)

if __name__ == "__main__":
    models_path = os.path.join("models", "lexis_nexis_unique")
    test_file = os.path.join("..", "datasets", "financial-fm", "LexisNexis_test_unique_v3.csv")
    output_file = os.path.join("results", "lexis_nexis_unique", "test_results_static.json")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    test_models_on_static_data(models_path, test_file, output_file)