import os
import pickle
import pandas as pd
import numpy as np
import torch
import statistics

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Assicurati che questi import siano corretti nel tuo ambiente
from models import MLPModel
from utils import save_results_to_json
# Se hidden_size non è importabile, definiscilo manualmente (es. 64 o 128)
try:
    from train_vembs_lexis import hidden_size
except ImportError:
    hidden_size = 128 

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Definizione esplicita delle colonne LexisNexis (nuovi nomi in inglese)
LEXIS_FEATURES = [
    '% Managers with Legal Action',
    '% Managers with Current PEP',
    '% Managers with Adverse Media',
    'Total Managers'
]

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
    """Carica i dati LexisNexis già processati, imputati e rinominati."""
    return pd.read_csv(csv_path)

def combine_test_features(embeddings, embedding_company_ids, lexis_df, target_col="D_fallite"):
    """
    Combina embedding e feature statiche LexisNexis usando i nomi colonne espliciti.
    """
    embedding_dict = {cid: embeddings[i] for i, cid in enumerate(embedding_company_ids)}
    
    matched_embeddings = []
    matched_static = []
    matched_labels = []
    matched_ids = []
    
    # Verifichiamo che le colonne esistano nel DF
    missing_cols = [c for c in LEXIS_FEATURES if c not in lexis_df.columns]
    if missing_cols:
        raise ValueError(f"Colonne mancanti nel DataFrame LexisNexis: {missing_cols}")
    
    for idx, row in lexis_df.iterrows():
        cid = row['BvD_ID']
        if cid in embedding_dict:
            matched_embeddings.append(embedding_dict[cid])
            # Estrazione delle 4 feature LexisNexis nell'ordine corretto
            matched_static.append(row[LEXIS_FEATURES].values)
            matched_labels.append(row[target_col])
            matched_ids.append(cid)
    
    if not matched_ids:
        raise ValueError("Nessuna corrispondenza trovata tra Embedding e LexisNexis ID.")

    X_combined = np.hstack([np.array(matched_embeddings), np.array(matched_static, dtype=np.float32)])
    y = np.array(matched_labels)
    
    print(f"Matched {len(matched_ids)} test companies. Combined Dim: {X_combined.shape[1]}")
    return X_combined, y, matched_ids

def load_and_evaluate_combined_model(model_name, strategy_suffix, models_root_path, X_test, y_test):
    """
    Carica i modelli salvati (fold) e valuta le performance sul test set.
    """
    print(f"\nEvaluating {model_name} with {strategy_suffix}...")
    
    # Percorso della cartella del modello (es: models/combined/RandomForest_mean_combined)
    model_folder = os.path.join(models_root_path, f"{model_name}_{strategy_suffix}")
    if not os.path.exists(model_folder):
        print(f"Model folder not found: {model_folder}")
        return None
    
    fold_files = sorted([f for f in os.listdir(model_folder) if f.startswith(f"{model_name}_{strategy_suffix}_fold")])
    
    scores = {'accuracy': [], 'precision': [], 'recall': [], 'f1_score': [], 'roc_auc': []}
    
    for fold_file in fold_files:
        fold_path = os.path.join(model_folder, fold_file)
        try:
            if fold_file.endswith('.pkl'):
                with open(fold_path, 'rb') as f:
                    model = pickle.load(f)
                y_pred = model.predict(X_test)
                y_pred_prob = model.predict_proba(X_test)
                
            elif fold_file.endswith('.pt'):
                # Ricostruzione modello MLP
                model = MLPModel(input_size=X_test.shape[1], hidden_size=hidden_size, output_size=2)
                model.load_state_dict(torch.load(fold_path, map_location='cpu', weights_only=True))
                model.eval()
                X_tensor = torch.FloatTensor(X_test)
                with torch.no_grad():
                    outputs = model(X_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    y_pred = torch.argmax(probabilities, dim=1).numpy()
                    y_pred_prob = probabilities.numpy()
            else:
                continue
            
            # Calcolo Metriche
            scores['accuracy'].append(accuracy_score(y_test, y_pred))
            scores['precision'].append(precision_score(y_test, y_pred, average='macro', zero_division=0))
            scores['recall'].append(recall_score(y_test, y_pred, average='macro', zero_division=0))
            scores['f1_score'].append(f1_score(y_test, y_pred, average='macro', zero_division=0))
            scores['roc_auc'].append(roc_auc_score(y_test, y_pred_prob[:, 1]))
            
        except Exception as e:
            print(f"Error loading {fold_file}: {e}")
            continue
    
    if not scores['accuracy']:
        return None

    # Calcolo medie e deviazioni standard
    formatted_results = {}
    print(f"\n*** Average metrics for {model_name}_{strategy_suffix} ***")
    for metric, values in scores.items():
        mean_val = statistics.mean(values)
        std_val = statistics.pstdev(values) if len(values) > 1 else 0.0
        formatted_results[metric] = (format_metric(metric, mean_val), format_metric(metric, std_val))
        print(f"  {metric.capitalize()}: {formatted_results[metric][0]} ± {formatted_results[metric][1]}")
    
    return formatted_results

def test_all_combined_models():
    # Path dataset
    embeddings_base_path = os.path.join("..", "datasets", "financial-fm", "vembs")
    lexis_test_path = os.path.join("..", "datasets", "financial-fm", "LexisNexis_test_unique_v3.csv")
    
    strategies = ['mean'] 
    model_names = ['LogisticRegression', 'RandomForest', 'MLP']
    models_root_path = os.path.join("models", "combined")
    all_results = {}
    
    if not os.path.exists(lexis_test_path):
        print(f"Errore: File LexisNexis non trovato in {lexis_test_path}")
        return
    
    lexis_test_df = load_lexis_nexis_data(lexis_test_path)
    
    for strategy in strategies:
        embeddings_path = os.path.join(embeddings_base_path, f"test_embeddings_{strategy}.pkl")
        
        if not os.path.exists(embeddings_path):
            print(f"Embedding non trovati per strategia: {strategy}")
            continue
            
        print(f"\n{'='*80}\nTESTING {strategy.upper()} STRATEGY WITH COMBINED FEATURES\n{'='*80}")
        
        try:
            embeddings, company_ids = load_embeddings(embeddings_path)
            
            # Combiniamo le feature usando la lista fissa LEXIS_FEATURES
            X_test, y_test, matched_ids = combine_test_features(
                embeddings, company_ids, lexis_test_df
            )
            
            for model_name in model_names:
                suffix = f"{strategy}_combined"
                metrics = load_and_evaluate_combined_model(
                    model_name, suffix, models_root_path, X_test, y_test
                )
                if metrics:
                    all_results[f"{model_name}_{suffix}"] = metrics
                
        except Exception as e:
            print(f"Error testing {strategy}: {e}")
            continue
    
    # Salvataggio Risultati
    output_json = os.path.join("results", "combined", "test_results_combined.json")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    save_results_to_json(all_results, output_json)
    print(f"\nRisultati salvati in: {output_json}")
    
    return all_results

if __name__ == "__main__":
    test_all_combined_models()