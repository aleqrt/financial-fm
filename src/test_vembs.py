import os
import pickle
import pandas as pd
import numpy as np
import torch
import statistics

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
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

def load_test_embeddings_and_labels(embeddings_path, labels_csv_path, target_col="D_fallite"):
    print(f"Loading test embeddings from: {embeddings_path}")
    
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
    
    X_test = np.array(matched_embeddings)
    y_test = np.array(matched_labels)
    
    print(f"Matched {len(X_test)} companies with test labels")
    return X_test, y_test, matched_company_ids


def load_and_evaluate_embedding_model(model_name, strategy, model_path, X_test, y_test):
    print(f"\nEvaluating {model_name} with {strategy} strategy...")
    
    model_folder = os.path.join(model_path, f"{model_name}_{strategy}")
    if not os.path.exists(model_folder):
        print(f"Model folder not found: {model_folder}")
        return None
    
    # Ordiniamo i file per avere un output sequenziale (fold1, fold2...) se possibile
    fold_files = sorted([f for f in os.listdir(model_folder) if f.startswith(f"{model_name}_{strategy}_fold")])
    
    if not fold_files:
        print(f"No fold models found in {model_folder}")
        return None
    
    scores = {
        'accuracy': [], 'precision': [], 'recall': [],
        'f1_score': [], 'roc_auc': []
    }
    
    for fold_file in fold_files:
        fold_path = os.path.join(model_folder, fold_file)
        
        # Estrazione numero fold dal nome file (es. ..._fold1.pkl)
        try:
            fold_id = fold_file.split('_fold')[-1].split('.')[0]
        except:
            fold_id = "?"

        try:
            if fold_file.endswith('.pkl'):
                with open(fold_path, 'rb') as f:
                    model = pickle.load(f)
                y_pred = model.predict(X_test)
                y_pred_prob = model.predict_proba(X_test)
                
            elif fold_file.endswith('.pt'):
                model = MLPModel(input_size=X_test.shape[1], hidden_size=64, output_size=2)
                model.load_state_dict(torch.load(fold_path, map_location='cpu'))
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
            print(f"Error loading {fold_file}: {e}")
            continue
    
    formatted_results = {}
    print(f"\n*** Average metrics for {model_name}_{strategy} ***")
    
    if scores['accuracy']:
        for metric, values in scores.items():
            mean_val = statistics.mean(values)
            std_val = statistics.pstdev(values) if len(values) > 1 else 0.0
            
            f_mean = format_metric(metric, mean_val)
            f_std = format_metric(metric, std_val)
            
            formatted_results[metric] = (f_mean, f_std)
            print(f"  {metric.capitalize()}: {f_mean} ± {f_std}")
        
        return formatted_results
    else:
        print("No valid predictions.")
        return None

def test_all_embedding_models():
    embeddings_base_path = os.path.join("..", "datasets", "financial-fm", "vembs")
    labels_csv_path = os.path.join("..", "datasets", "financial-fm", "test_data_v1.csv")
    lexis_path = os.path.join("..", "datasets", "financial-fm", "LexisNexis_test_unique_v1.csv")
    
    strategies = ['mean']
    model_names = ['LogisticRegression', 'RandomForest', 'MLP']
    
    all_results = {}
    lexis_df = pd.read_csv(lexis_path)

    for strategy in strategies:
        embeddings_path = os.path.join(embeddings_base_path, f"test_embeddings_{strategy}.pkl")
        models_path = os.path.join("models", f"embeddings")
        
        if not os.path.exists(embeddings_path):
            continue
        
        print(f"\n{'='*60}")
        print(f"Testing {strategy} pooling strategy")
        print(f"{'='*60}")
        
        try:
            X_test, y_test, company_ids = load_test_embeddings_and_labels(embeddings_path, labels_csv_path)
            
            # Filter match lexis
            lexis_company_ids = set(lexis_df['BvD_ID'].unique())
            filtered_indices = [i for i, cid in enumerate(company_ids) if cid in lexis_company_ids]
            X_test = X_test[filtered_indices] 
            y_test = y_test[filtered_indices]
            
            print(f"Using {len(X_test)} filtered embeddings.")
    
            for model_name in model_names:
                metrics = load_and_evaluate_embedding_model(
                    model_name, strategy, models_path, X_test, y_test
                )
                if metrics:
                    all_results[f"{model_name}_{strategy}"] = metrics
                
        except Exception as e:
            print(f"Error testing {strategy}: {e}")
            continue
    
    output_json = os.path.join("results", f"embeddings", "test_results_embeddings.json")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    save_results_to_json(all_results, output_json)
    
    return all_results

if __name__ == "__main__":
    test_all_embedding_models()