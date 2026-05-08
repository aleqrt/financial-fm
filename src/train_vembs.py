import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import statistics
import torch
from imblearn.combine import SMOTETomek
from collections import Counter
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
        return f"{value:.4f}"

def load_embeddings_and_labels(embeddings_path, labels_csv_path, target_col="D_fallite"):
    print(f"Loading embeddings from: {embeddings_path}")
    with open(embeddings_path, 'rb') as f:
        embedding_data = pickle.load(f)
    
    embeddings = embedding_data['embeddings']
    company_ids = embedding_data['company_ids']
    
    df_labels = pd.read_csv(labels_csv_path)
    df_labels_latest = df_labels.groupby('BvD_ID')[target_col].last().reset_index()
    
    matched_labels = []
    matched_embeddings = []
    matched_company_ids = []
    
    for i, company_id in enumerate(company_ids):
        label_row = df_labels_latest[df_labels_latest['BvD_ID'] == company_id]
        if not label_row.empty:
            label = label_row[target_col].iloc[0]
            matched_labels.append(label)
            matched_embeddings.append(embeddings[i])
            matched_company_ids.append(company_id)
    
    X = np.array(matched_embeddings)
    y = np.array(matched_labels)
    
    print(f"Matched {len(X)} companies with labels")
    return X, y, matched_company_ids

def train_and_evaluate_embeddings(models, X, y, cv=5, model_path="models", strategy_name=""):
    os.makedirs(model_path, exist_ok=True)
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    results = {}

    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name} on {strategy_name} embeddings")
        print(f"{'='*60}")
        
        model_folder = os.path.join(model_path, f"{model_name}_{strategy_name}")
        os.makedirs(model_folder, exist_ok=True)

        scores = {
            'accuracy': [], 'precision': [], 'recall': [],
            'f1_score': [], 'roc_auc': []
        }

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            try:
                counts = Counter(y_train)
                class_min = min(counts, key=counts.get)
                class_maj = max(counts, key=counts.get)
                n_min = counts[class_min]
                n_maj = counts[class_maj]
                n_min_target = min(n_min * 2, n_maj)

                sampling_strategy = {class_min: n_min_target, class_maj: n_maj}
                smt = SMOTETomek(random_state=42, sampling_strategy=sampling_strategy)
                X_train, y_train = smt.fit_resample(X_train, y_train)
            except ValueError as e:
                print(f"WARNING: SMOTETomek failed for fold {fold_idx} ({e}), proceeding without resampling.")

            if hasattr(model, 'fit'):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                y_pred_prob = model.predict_proba(X_val)
            else:
                if isinstance(model, MLPModel):
                    model = MLPModel(input_size=X.shape[1], hidden_size=64, output_size=2)
                y_pred, y_pred_prob = train_pytorch_model(model, X_train, y_train, X_val, y_val)

            acc = accuracy_score(y_val, y_pred)
            prec = precision_score(y_val, y_pred, average='macro', zero_division=0)
            rec = recall_score(y_val, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
            roc = roc_auc_score(y_val, y_pred_prob[:, 1])

            scores['accuracy'].append(acc)
            scores['precision'].append(prec)
            scores['recall'].append(rec)
            scores['f1_score'].append(f1)
            scores['roc_auc'].append(roc)

            print(f"Fold {fold_idx} => "
                  f"Acc: {format_metric('accuracy', acc)}, "
                  f"Prec: {format_metric('precision', prec)}, "
                  f"Rec: {format_metric('recall', rec)}, "
                  f"F1: {format_metric('f1_score', f1)}, "
                  f"ROC: {format_metric('roc_auc', roc)}")

            if hasattr(model, 'fit'):
                with open(os.path.join(model_folder, f"{model_name}_{strategy_name}_fold{fold_idx}.pkl"), "wb") as f:
                    pickle.dump(model, f)
            else:
                torch.save(model.state_dict(), os.path.join(model_folder, f"{model_name}_{strategy_name}_fold{fold_idx}.pt"))

        formatted_results = {}
        print(f"\n*** Final results for {model_name} on {strategy_name} ***")
        for metric, values in scores.items():
            mean_val = statistics.mean(values)
            std_val = statistics.pstdev(values)
            
            f_mean = format_metric(metric, mean_val)
            f_std = format_metric(metric, std_val)
            
            formatted_results[metric] = (f_mean, f_std)
            print(f"  {metric.capitalize()}: {f_mean} ± {f_std}")

        results[f"{model_name}_{strategy_name}"] = formatted_results

    return results

def train_all_embedding_strategies():
    embeddings_base_path = os.path.join("..", "datasets", "financial-fm", "vembs")
    labels_csv_path = os.path.join("..", "datasets", "financial-fm", "train_data_v1.csv")
    lexis_path = os.path.join("..", "datasets", "financial-fm", "LexisNexis_train_unique_v3.csv")
    lexis_df = pd.read_csv(lexis_path)

    strategies = ['mean']
    all_results = {}
    
    for strategy in strategies:
        embeddings_path = os.path.join(embeddings_base_path, f"train_embeddings_{strategy}.pkl")
        models_path = os.path.join("models", "embeddings")

        if not os.path.exists(embeddings_path):
            continue
        
        try:
            X, y, company_ids = load_embeddings_and_labels(embeddings_path, labels_csv_path)
            lexis_company_ids = set(lexis_df['BvD_ID'].unique())
            filtered_indices = [i for i, cid in enumerate(company_ids) if cid in lexis_company_ids]
            X = X[filtered_indices] 
            y = y[filtered_indices]
            
            models = {
                "LogisticRegression": LogisticRegression(C=0.5, solver="lbfgs", class_weight='balanced', max_iter=10000),
                "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42),
                "MLP": MLPModel(input_size=X.shape[1], hidden_size=64, output_size=2)
            }
            
            strategy_results = train_and_evaluate_embeddings(
                models, X, y, cv=5, model_path=models_path, strategy_name=strategy
            )
            all_results.update(strategy_results)
            
        except Exception as e:
            print(f"Error processing {strategy} strategy: {e}")
            continue
    
    output_json = os.path.join("results", "embeddings", "train_results_embeddings.json")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    save_results_to_json(all_results, output_json)
    
    return all_results

if __name__ == "__main__":
    train_all_embedding_strategies()