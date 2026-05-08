import os
import torch
import pickle
import statistics
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from models import MLPModel

from imblearn.combine import SMOTETomek
from collections import Counter

from utils import save_results_to_json, train_pytorch_model

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module='sklearn.*')
warnings.filterwarnings("ignore", category=FutureWarning, module='imblearn.*')

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
hidden_size = 256

def format_metric(name, value):
    """Helper per formattare le metriche secondo le specifiche."""
    if name.lower() in ['accuracy', 'precision', 'recall']:
        return f"{value * 100:.2f}%"
    elif name.lower() == 'roc_auc':
        return f"{value:.3f}"
    else:
        return f"{value:.4f}"

def load_embeddings(embeddings_path):
    with open(embeddings_path, 'rb') as f:
        embedding_data = pickle.load(f)
    return embedding_data['embeddings'], embedding_data['company_ids']

def load_lexis_nexis_data(csv_path):
    return pd.read_csv(csv_path)

def combine_embeddings_and_static_features(embeddings, embedding_company_ids, lexis_df, target_col="D_fallite"):
    print("\n=== Combining Embeddings with LexisNexis Features ===")
    col_exclusions = ["BvD_ID", target_col]
    static_feature_cols = [c for c in lexis_df.columns if c not in col_exclusions]
    
    embedding_dict = {cid: embeddings[i] for i, cid in enumerate(embedding_company_ids)}
    
    matched_embeddings = []
    matched_static = []
    matched_labels = []
    matched_ids = []
    
    for idx, row in lexis_df.iterrows():
        cid = row['BvD_ID']
        if cid in embedding_dict:
            matched_embeddings.append(embedding_dict[cid])
            matched_static.append(row[static_feature_cols].values)
            matched_labels.append(row[target_col])
            matched_ids.append(cid)
    
    X_combined = np.hstack([np.array(matched_embeddings), np.array(matched_static, dtype=np.float32)])
    y = np.array(matched_labels)
    
    print(f"  Matched {len(matched_ids)} companies. Total Dim: {X_combined.shape[1]}")
    return X_combined, y, matched_ids, {}

def train_and_evaluate_combined(models, X, y, cv=5, model_path="models", strategy_name="combined"):
    os.makedirs(model_path, exist_ok=True)
    kf = KFold(n_splits=cv, shuffle=True, random_state=SEED)
    results = {}

    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name} on {strategy_name}")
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
                n_min = min(counts.values())
                n_maj = max(counts.values())
                
                # Retrieve class labels
                class_min = min(counts, key=counts.get)
                class_maj = max(counts, key=counts.get)
                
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
                    model = MLPModel(input_size=X.shape[1], hidden_size=hidden_size, output_size=2)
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
        print(f"\n*** Final results for {model_name} ***")
        for metric, values in scores.items():
            mean_val = statistics.mean(values)
            std_val = statistics.pstdev(values)
            
            f_mean = format_metric(metric, mean_val)
            f_std = format_metric(metric, std_val)
            
            formatted_results[metric] = (f_mean, f_std)
            print(f"  {metric.capitalize()}: {f_mean} ± {f_std}")

        results[f"{model_name}_{strategy_name}"] = formatted_results

    return results

def train_all_combined_strategies():
    embeddings_base_path = os.path.join("..", "datasets", "financial-fm", "vembs")
    lexis_train_path = os.path.join("..", "datasets", "financial-fm", "LexisNexis_train_unique_v3.csv")
    strategies = ['mean']
    all_results = {}
    lexis_train_df = load_lexis_nexis_data(lexis_train_path)
    
    for strategy in strategies:
        embeddings_path = os.path.join(embeddings_base_path, f"train_embeddings_{strategy}.pkl")
        models_path = os.path.join("models", f"combined")

        if not os.path.exists(embeddings_path):
            continue
        
        try:
            embeddings, company_ids = load_embeddings(embeddings_path)
            X_combined, y, matched_ids, feature_info = combine_embeddings_and_static_features(
                embeddings, company_ids, lexis_train_df
            )
            
            models = {
                "LogisticRegression": LogisticRegression(C=0.5, solver="lbfgs", class_weight='balanced', max_iter=10000),
                "RandomForest": RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_split=10,
                                                       max_features='sqrt', class_weight='balanced', random_state=SEED),
                "MLP": MLPModel(input_size=X_combined.shape[1], hidden_size=hidden_size, output_size=2)
            }
            
            strategy_results = train_and_evaluate_combined(
                models, X_combined, y, cv=5, 
                model_path=models_path, 
                strategy_name=f"{strategy}_combined"
            )
            all_results.update(strategy_results)
            
        except Exception as e:
            print(f"Error processing {strategy} strategy: {e}")
            continue
    
    output_json = os.path.join("results", f"combined", "train_results_combined.json")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    save_results_to_json(all_results, output_json)
    
    return all_results

if __name__ == "__main__":
    train_all_combined_strategies()