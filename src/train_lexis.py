import os
import pickle
import pandas as pd
import numpy as np
import statistics

from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.combine import SMOTETomek
from collections import Counter
import torch
from models import MLPModel
from utils import save_results_to_json, train_pytorch_model

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module='sklearn.*')
warnings.filterwarnings("ignore", category=FutureWarning, module='imblearn.*')

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

def format_metric(name, value):
    """Helper per formattare le metriche secondo le specifiche."""
    if name.lower() in ['accuracy', 'precision', 'recall']:
        return f"{value * 100:.2f}%"
    elif name.lower() == 'roc_auc':
        return f"{value:.3f}"
    else:
        # F1 e altri default a 4 cifre
        return f"{value:.4f}"

def train_and_evaluate_static(models, X, y, cv=5, model_path="models"):
    os.makedirs(model_path, exist_ok=True)
    kf = KFold(n_splits=cv, shuffle=True, random_state=SEED)
    results = {}

    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print(f"{'='*60}")
        
        model_folder = os.path.join(model_path, model_name)
        os.makedirs(model_folder, exist_ok=True)

        scores = {
            'accuracy': [], 'precision': [], 'recall': [], 
            'f1_score': [], 'roc_auc': []
        }

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # SMOTETomek Logic
            try:
                counts = Counter(y_train)
                class_min = min(counts, key=counts.get)
                class_maj = max(counts, key=counts.get)
                n_min = counts[class_min]
                n_maj = counts[class_maj]
                n_min_target = min(n_min * 2, n_maj) # Safety cap at majority

                sampling_strategy = {class_min: n_min_target, class_maj: n_maj}
                smt = SMOTETomek(random_state=SEED, sampling_strategy=sampling_strategy)
                X_train, y_train = smt.fit_resample(X_train, y_train)
            except ValueError:
                pass # Skip if error

            # Training
            if hasattr(model, 'fit'):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                if hasattr(model, "predict_proba"):
                    y_pred_prob = model.predict_proba(X_val)
                else:
                    y_pred_prob = np.zeros((len(y_val), 2))
                    y_pred_prob[:, 1] = y_pred
            else:
                if isinstance(model, MLPModel):
                    curr_model = MLPModel(input_size=X.shape[1], hidden_size=64, output_size=2)
                else:
                    curr_model = model
                y_pred, y_pred_prob = train_pytorch_model(curr_model, X_train, y_train, X_val, y_val)
                model = curr_model

            # Calcolo raw metrics
            acc = accuracy_score(y_val, y_pred)
            prec = precision_score(y_val, y_pred, average='macro', zero_division=0)
            rec = recall_score(y_val, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
            try:
                roc = roc_auc_score(y_val, y_pred_prob[:, 1]) if y_pred_prob.shape[1] == 2 else 0.5
            except:
                roc = 0.5

            scores['accuracy'].append(acc)
            scores['precision'].append(prec)
            scores['recall'].append(rec)
            scores['f1_score'].append(f1)
            scores['roc_auc'].append(roc)

            # Print Fold Metrics Uniformato
            print(f"Fold {fold_idx} => "
                  f"Acc: {format_metric('accuracy', acc)}, "
                  f"Prec: {format_metric('precision', prec)}, "
                  f"Rec: {format_metric('recall', rec)}, "
                  f"F1: {format_metric('f1_score', f1)}, "
                  f"ROC: {format_metric('roc_auc', roc)}")

            # Save fold model
            if hasattr(model, 'fit'):
                with open(os.path.join(model_folder, f"{model_name}_fold{fold_idx}.pkl"), "wb") as f:
                    pickle.dump(model, f)
            else:
                torch.save(model.state_dict(), os.path.join(model_folder, f"{model_name}_fold{fold_idx}.pt"))

        # Aggregazione e Formattazione Finale
        formatted_results = {}
        print(f"\n*** Final Results for {model_name} ***")
        
        for metric, values in scores.items():
            mean_val = statistics.mean(values)
            std_val = statistics.pstdev(values) if len(values) > 1 else 0.0
            
            # Formattazione stringa
            f_mean = format_metric(metric, mean_val)
            f_std = format_metric(metric, std_val)
            
            # Salvataggio nel dizionario (Mean, Std) come stringhe formattate
            formatted_results[metric] = (f_mean, f_std)
            
            print(f"  {metric.capitalize()}: {f_mean} ± {f_std}")

        results[model_name] = formatted_results

    return results

if __name__ == "__main__":
    models_path = os.path.join("models", "lexis_nexis_unique")
    data_path = os.path.join("..", "datasets", "financial-fm", "LexisNexis_train_unique_v3.csv")
    
    df = pd.read_csv(data_path)
    target_col = "D_fallite"
    col_exclusions = ["BvD_ID", target_col]
    feature_cols = [c for c in df.columns if c not in col_exclusions]

    X = df[feature_cols].values
    y = df[target_col].values

    models = {
        "LogisticRegression": LogisticRegression(C=0.5, solver="lbfgs", max_iter=10000),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        "MLP": MLPModel(input_size=len(feature_cols), hidden_size=64, output_size=2)
    }

    results = train_and_evaluate_static(models, X, y, cv=5, model_path=models_path)

    output_json = os.path.join("results", "lexis_nexis_unique", "train_results_static.json")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    save_results_to_json(results, output_json)