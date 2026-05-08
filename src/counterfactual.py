import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mode

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict

from sklearn.inspection import permutation_importance
import shap

import warnings
warnings.filterwarnings("ignore")

# --- Configuration & Constants ---
SEED = 42
np.random.seed(SEED)

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})

# Numero di K vicini
K = 10

# --- Path & Directory Setup ---
DATASETS_DIR = os.path.join("..", "datasets", "financial-fm")
VEMBS_DIR = os.path.join(DATASETS_DIR, "vembs")

SCALER_PATH = os.path.join("models", "numerical_encoder", "numerical_scaler.pkl")

VEMB_MODEL_DIR = os.path.join("models", "embeddings", "RandomForest_mean")
COMB_MODEL_DIR = os.path.join("models", "combined", "RandomForest_mean_combined")

FIGURES_DIR = os.path.join("figures", "counterfactual", f"k-{str(K)}")

train_emb_path = os.path.join(VEMBS_DIR, "train_embeddings_mean.pkl")
train_labels_path = os.path.join(DATASETS_DIR, "train_data_v1.csv")
lexis_train_path = os.path.join(DATASETS_DIR, "LexisNexis_train_unique_v3.csv")

vemb_model_path = os.path.join(VEMB_MODEL_DIR, "RandomForest_mean_fold4.pkl")
combo_model_path = os.path.join(COMB_MODEL_DIR, "RandomForest_mean_combined_fold4.pkl")

# Cartelle Output
out_embs = os.path.join(FIGURES_DIR, "vembs")
out_balanced = os.path.join(FIGURES_DIR, "balanced")
out_combo = os.path.join(FIGURES_DIR, "combined")
for d in [out_embs, out_balanced, out_combo]: 
    os.makedirs(d, exist_ok=True)

FEATURES_TO_PLOT = [
    'Employees', 'Intangible Assets', 'Tangible Assets', 
    'Inventories', 'Accounting Receivables', 'Cash and Cash Equivalents', 
    'Total Assets', 'Equity', 'Debt_tot',
    'Sales', 'Costs of Good Sold', 'Ebit',
    'Financial Interests', 'Taxes', 'Net Income',
]

VISUAL_NAME_MAP = {
    'Debt_tot': 'Debt tot',
    'Cash and Cash Equivalents': 'Cash & Equivalents',
    'Costs of Good Sold': 'Costs of Goods Sold',
    'Ebit': 'EBIT'
}

LEXIS_NAME = {
    '% Managers with Legal Action': '% Managers with Legal Action',
    '% Managers with Current PEP': '% Managers with Current PEP',
    '% Managers with Adverse Media': '% Managers with Adverse Media',
    'Total Managers': 'Total Managers',
}

YEARS = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
HEATMAP_VMIN = -0.4
HEATMAP_VMAX = 0.4
LEXIS_BAR_XMIN = -0.25 
LEXIS_BAR_XMAX = 0.25


###############################
# Data Loading Functions 
###############################
def load_scaler_objects():
    print("Loading preprocessing objects...")
    objects = {}
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, 'rb') as f:
            objects['num_scaler'] = pickle.load(f)
    else:
        objects['num_scaler'] = None
    return objects


def load_embeddings_and_labels(embeddings_path, labels_csv_path, target_col="D_fallite", allowed_ids=None):
    print(f"Loading embeddings from: {embeddings_path}")
    with open(embeddings_path, 'rb') as f:
        embedding_data = pickle.load(f)

    embeddings = embedding_data['embeddings']
    company_ids = embedding_data['company_ids']

    df_labels = pd.read_csv(labels_csv_path)
    df_labels_latest = df_labels.groupby('BvD_ID')[target_col].last().reset_index()
    
    label_map = dict(zip(df_labels_latest['BvD_ID'], df_labels_latest[target_col]))
    allowed_set = set(allowed_ids) if allowed_ids is not None else None

    matched_X, matched_y, matched_ids = [], [], []

    for i, cid in enumerate(company_ids):
        if cid in label_map:
            if allowed_set is not None and cid not in allowed_set:
                continue
            matched_X.append(embeddings[i])
            matched_y.append(label_map[cid])
            matched_ids.append(cid)

    X = np.array(matched_X)
    y = np.array(matched_y)
    ids = np.array(matched_ids)
    print(f"Matched {len(X)} companies.")
    return X, y, ids


def load_raw_time_series(csv_path):
    print(f"Loading raw time series from: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df.sort_values(by=['BvD_ID', 'year'])
    return df


def get_company_series(company_id, source_df, feature_cols):
    company_data = source_df[source_df['BvD_ID'] == company_id].sort_values('year')
    if company_data.empty: return None
    if isinstance(feature_cols, list):
        missing = [c for c in feature_cols if c not in company_data.columns]
        if missing: return None 
        return company_data[feature_cols].reset_index(drop=True)
    else:
        return company_data[[feature_cols]] if feature_cols in company_data.columns else None


###############################
# Helper functions
###############################
def align_and_compute_diff(target_id, neighbor_ids, df_source, feature_cols, scaler):
    df_tgt = get_company_series(target_id, df_source, feature_cols)
    if df_tgt is None or df_tgt.empty:
        return None, None, 0

    neighbor_dfs = []
    min_len = len(df_tgt)

    for nid in neighbor_ids:
        df_n = get_company_series(nid, df_source, feature_cols)
        if df_n is not None and not df_n.empty:
            neighbor_dfs.append(df_n)
            if len(df_n) < min_len:
                min_len = len(df_n)

    if min_len == 0 or not neighbor_dfs:
        return None, None, 0

    tgt_cropped = df_tgt.iloc[:min_len][feature_cols]
    tgt_vals = tgt_cropped.values
    neighbor_vals_list = [df.iloc[:min_len][feature_cols].values for df in neighbor_dfs]
    neighbors_stack = np.array(neighbor_vals_list)

    neighbor_mean = np.mean(neighbors_stack, axis=0)
    
    diff_matrix_norm = np.zeros_like(tgt_vals, dtype=float)
    annot_matrix = np.empty(tgt_vals.shape, dtype=object)
    scaler = scaler.get('num_scaler') if scaler else None

    for col_idx, col_name in enumerate(feature_cols):
        val_tgt = tgt_vals[:, col_idx]
        val_neigh_avg = neighbor_mean[:, col_idx]

        if scaler and hasattr(scaler, 'feature_names_in_') and col_name in scaler.feature_names_in_:
            scaler_idx = np.where(scaler.feature_names_in_ == col_name)[0][0]
            n_features = len(scaler.feature_names_in_)
            tmp_tgt = np.zeros((len(val_tgt), n_features))
            tmp_tgt[:, scaler_idx] = val_tgt
            real_tgt = scaler.inverse_transform(tmp_tgt)[:, scaler_idx]
            tmp_neigh = np.zeros((len(val_neigh_avg), n_features))
            tmp_neigh[:, scaler_idx] = val_neigh_avg
            real_neigh = scaler.inverse_transform(tmp_neigh)[:, scaler_idx]
            real_diff = real_tgt - real_neigh
            annot_matrix[:, col_idx] = [format_financial_diff(v) for v in real_diff]
            diff_matrix_norm[:, col_idx] = val_tgt - val_neigh_avg
        else:
            diff_val = val_tgt - val_neigh_avg
            annot_matrix[:, col_idx] = np.round(diff_val, 2)
            diff_matrix_norm[:, col_idx] = diff_val

    df_diff = pd.DataFrame(diff_matrix_norm, columns=feature_cols)
    df_annot = pd.DataFrame(annot_matrix, columns=feature_cols)
    
    if min_len <= len(YEARS):
        idx_vals = YEARS[:min_len]
    else:
        idx_vals = range(min_len)
    df_diff.index = idx_vals
    df_annot.index = idx_vals

    return df_diff, df_annot, min_len


def format_financial_diff(val):
    if pd.isna(val): return ""
    if abs(val) >= 1_000_000:
        return f"{val/1_000_000:+.1f}M"
    elif abs(val) >= 1_000:
        return f"{val/1_000:+.0f}k"
    elif abs(val) < 1 and val != 0:
        return f"{val:+.2f}"
    else:
        return f"{val:+.1f}"


###############################
# Plotting Functions
###############################
def plot_combined_analysis(target_id, df_diff_ts, df_annot_ts, diff_static, lexis_name, pca_data, neighbors_idx, save_dir, analysis_name=""):
    fig = plt.figure(figsize=(24, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 0.8]) 

    # 1. Heatmap Finanziaria
    ax_heat = fig.add_subplot(gs[0])
    if df_diff_ts is not None:
        plot_data = df_diff_ts.rename(columns=VISUAL_NAME_MAP)
        annot_data = df_annot_ts.rename(columns=VISUAL_NAME_MAP)
        sns.heatmap(
            plot_data.T, annot=annot_data.T, ax=ax_heat, cmap='RdBu_r', center=0,
            linewidths=0.5, linecolor='white', vmin=HEATMAP_VMIN, vmax=HEATMAP_VMAX,
            fmt="", annot_kws={"size": 12}, cbar=False
        )
        ax_heat.set_title(f"Financial Gap - {target_id}")

    # 2. Barplot Lexis NexisNexis con nomi corretti
    ax_bar = fig.add_subplot(gs[1])
    
    # Applichiamo il mapping dei nomi alle lexis_name per il plot
    display_labels = [LEXIS_NAME.get(n, n) for n in lexis_name]
    
    colors = ['#d65f5f' if val > 0 else '#5f9ed1' for val in diff_static]
    y_pos = np.arange(len(display_labels))
    
    ax_bar.barh(y_pos, diff_static, color=colors, alpha=0.8, edgecolor='black')
    ax_bar.axvline(0, color='black', linewidth=0.8)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(display_labels)
    ax_bar.set_xlim(LEXIS_BAR_XMIN, LEXIS_BAR_XMAX)
    ax_bar.set_title("Lexis NexisNexis Gap")
    ax_bar.invert_yaxis() 

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{target_id}_{analysis_name}.png"), dpi=350)
    plt.close(fig)


def plot_vembs_analysis(target_id, df_diff, df_annot, pca_data, neighbors_idx, save_dir):
    fig, ax_heat = plt.subplots(figsize=(18, 8))
    plot_data = df_diff.rename(columns=VISUAL_NAME_MAP)
    sns.heatmap(
        plot_data.T, annot=df_annot.T, fmt="", ax=ax_heat, 
        cmap='RdBu_r', center=0, linewidths=0.5, linecolor='white', 
        vmin=HEATMAP_VMIN, vmax=HEATMAP_VMAX,
        annot_kws={"size": 12}, cbar=False
    )
    ax_heat.set_title(f"Financial Gap (Target - Neighbors)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{target_id}_analysis.png"), dpi=350)
    plt.close(fig)


###############################
# Counterfactual function
###############################
def run_counterfactual_pipeline(target_indices, X_std, healthy_mask, all_ids, knn_model, df_ts, 
                                plotting_func, save_dir, analysis_type="", scaler=None, **kwargs):
    
    # healthy_ids sono gli ID delle aziende sane
    healthy_ids = all_ids[healthy_mask]
    
    for idx in target_indices[:20]:
        target_id = all_ids[idx]
        
        # Trova i vicini nel pool dei sani
        _, neighbors_idx_in_pool = knn_model.kneighbors(X_std[idx].reshape(1, -1))
        neighbor_ids = healthy_ids[neighbors_idx_in_pool[0]]
        
        # Indici globali per recuperare i dati statici
        neighbor_global_indices = [np.where(all_ids == nid)[0][0] for nid in neighbor_ids]

        # Gap Finanziario (Time Series)
        df_diff_ts, df_annot_ts, _ = align_and_compute_diff(
            target_id, neighbor_ids, df_ts, FEATURES_TO_PLOT, scaler
        )
        
        if analysis_type == "embs":
            plotting_func(target_id, df_diff_ts, df_annot_ts, None, None, save_dir)
            
        elif analysis_type in ["combined", "balanced"]:
            # RECUPERO DATI STATICI (LexisNexis)
            static_df = kwargs['static_data']
            
            # Usiamo .iloc[idx] per estrarre la riga del target come array
            target_static_val = static_df.iloc[idx].values
            
            # Usiamo .iloc[list] per estrarre le righe dei vicini e calcolare la media
            neighbor_static_vals = static_df.iloc[neighbor_global_indices].values
            
            diff_static = target_static_val - np.mean(neighbor_static_vals, axis=0)
            
            plotting_func(target_id, df_diff_ts, df_annot_ts,
                          diff_static, kwargs['lexis_name'], None, 
                          None, save_dir, analysis_type
                         )

        print(f"Processed {analysis_type} Analysis: {target_id}")


###############################
# Features importance plot
###############################
def plot_importance_precalculated(models, datasets, lexis_names, y):
    """
    Parametri:
    - models: lista di [vemb_model, combo_model, balanced_model]
    - datasets: lista di [X_emb, X_full, X_balanced]
    - lexis_names: lista dei nomi delle feature LexisNexis
    - y: target (necessario per permutation importance)
    """
    
    # 1. Preparazione Nomi Feature
    ln_names_en = [LEXIS_NAME.get(c, c) for c in lexis_names]
    n_emb = datasets[0].shape[1]
    
    # Costruiamo le liste dei nomi per ogni scenario
    # Nota: per il terzo scenario, dobbiamo sapere quali indici di embedding sono stati usati.
    # Assumo che siano i top-N calcolati in fase di creazione di balanced_model.
    # Se non li hai salvati, dobbiamo ricavarli dagli indici originali.
    
    feature_names_list = [
        [f"Emb_{i}" for i in range(n_emb)], # Scenario 1
        [f"Emb_{i}" for i in range(n_emb)] + ln_names_en, # Scenario 2
        [f"Top_Emb_{i}" for i in range(datasets[2].shape[1] - len(ln_names_en))] + ln_names_en # Scenario 3
    ]

    scenario_labels = [
        'Embs', 
        'Embs + LexisNexis', 
        'Top-N Embs + LexisNexis'
    ]

    # 2. Plotting Grid (3 righe x 2 colonne: Gini vs Permutation)
    fig, axes = plt.subplots(3, 2, figsize=(20, 18))
    metrics_titles = ['Gini', 'Permutation Importance']

    for i, (model, X_data, f_names) in enumerate(zip(models, datasets, feature_names_list)):
        print(f"Calcolo importanze per: {scenario_labels[i]}...")
        
        # --- 1. Gini Importance (Precalcolata nel modello) ---
        fi_vals = model.feature_importances_
        
        # --- 2. Permutation Importance (Richiede X e y) ---
        pi_res = permutation_importance(model, X_data, y, n_repeats=5, random_state=SEED, n_jobs=-1)
        pi_vals = pi_res.importances_mean

        all_metrics = [fi_vals, pi_vals]

        for col_idx, vals in enumerate(all_metrics):
            ax = axes[i, col_idx]
            
            # Selezione top 8
            top_idx = np.argsort(vals)[::-1][:8]
            plot_vals = vals[top_idx]
            plot_names = [f_names[k] for k in top_idx]
            
            # Colore: Rosso per Lexis, Blu per Embeddings
            colors = ['#d65f5f' if any(kw in name for kw in ['%', 'Managers']) else '#5f9ed1' for name in plot_names]
            
            sns.barplot(x=plot_vals, y=plot_names, ax=ax, palette=colors)
            ax.set_title(f"{scenario_labels[i]}\n{metrics_titles[col_idx]}", fontweight='bold')
            if i == 2: ax.set_xlabel("Score")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "feature_importance_comparison.png"), dpi=350)
    plt.show()


###############################
# Main
###############################
if __name__ == "__main__":
    # Load scaler
    scaler = load_scaler_objects()

    # Carichiamo gli embedding e i loro ID originali
    X_emb, y_labels, ids_raw = load_embeddings_and_labels(train_emb_path, train_labels_path)
    
    # Carichiamo Lexis
    df_lexis_raw = pd.read_csv(lexis_train_path)
    
    # Creiamo un DataFrame di supporto per fare il merge/allineamento corretto
    df_ids = pd.DataFrame({'BvD_ID': ids_raw})
    df_lexis_aligned = pd.merge(df_ids, df_lexis_raw, on='BvD_ID', how='left')
    
    lexis_features = [c for c in df_lexis_aligned.columns if c not in ['BvD_ID', 'D_fallite']]
    X_lexis = df_lexis_aligned[lexis_features]

    # get the names and number of cols in lexis nexis
    lexis_name = [c for c in X_lexis.columns if c not in ['BvD_ID', 'D_fallite']]
    N_LEXIS = len(lexis_name)

    # IDs for matching the raws in the different datasets
    final_ids = ids_raw 

    # Carichiamo le serie temporali originali
    df_ts = load_raw_time_series(train_labels_path)
    
    # Caricamento modelli
    with open(vemb_model_path, "rb") as f:
        vemb_model = pickle.load(f)
    
    ###############################
    # Analisi Controfattuale: embeddings 
    ###############################
    print("\n--- Running Counterfactual Analysis on VEMBS ONLY ---")
    
    # Training finale su tutto il dataset
    y_pred_base = vemb_model.predict(X_emb)
    
    # Identificazione Casi (Sani vs TP)
    mask_h_base = (y_pred_base == 0)
    tp_idx_base = np.where((y_labels == 1) & (y_pred_base == 1))[0]
    
    if np.sum(mask_h_base) > 0 and len(tp_idx_base) > 0:
        knn_base = NearestNeighbors(n_neighbors=K).fit(X_emb[mask_h_base])
        
        run_counterfactual_pipeline(
            target_indices=tp_idx_base,
            X_std=X_emb,
            healthy_mask=mask_h_base,
            all_ids=final_ids,
            knn_model=knn_base,
            df_ts=df_ts,
            plotting_func=plot_vembs_analysis,
            save_dir=out_embs,
            analysis_type="embs",
            scaler=scaler
        )
    else:
        print("Skipping Baseline: No healthy neighbors or no TP found.")

    ###############################
    # Analisi Controfattuale: all vembs + N Lexis Nexis
    ###############################
    print("\n--- Running Counterfactual Analysis on COMBINED ---")
    
    with open(combo_model_path, "rb") as f:
        combo_model = pickle.load(f)
        
    X_combo = np.concatenate([X_emb, X_lexis.values], axis=1)
    print(f"Combined X: {X_combo.shape}")

    # Scale combined features before KNN (MAE embeddings ~[-2,2] vs LexisNexis integer counts)
    scaler_knn_combo = StandardScaler()
    X_combo_scaled = scaler_knn_combo.fit_transform(X_combo)

    # Pipeline Controfattuale
    y_pred_combo = combo_model.predict(X_combo)

    mask_h_combo = (y_pred_combo == 0)
    tp_idx_combo = np.where((y_labels == 1) & (y_pred_combo == 1))[0]

    if np.sum(mask_h_combo) > 0 and len(tp_idx_combo) > 0:
        # KNN nello spazio ad alta dimensione (all embs + Lexis Nexis)
        knn_combo = NearestNeighbors(n_neighbors=K).fit(X_combo_scaled[mask_h_combo])

        run_counterfactual_pipeline(
            target_indices=tp_idx_combo,
            X_std=X_combo_scaled,
            healthy_mask=mask_h_combo,
            all_ids=final_ids,
            knn_model=knn_combo,
            df_ts=df_ts,
            plotting_func=plot_combined_analysis,
            save_dir=out_combo,
            analysis_type="combined",
            static_data=X_lexis,
            lexis_name=lexis_name,
            scaler=scaler,
            analysis_name="combined"
        )
    else:
        print("Skipping COMBINED: No healthy neighbors or no TP found.")

    
    ###############################
    # Analisi Controfattuale: top-N embs + N Lexis Nexis 
    ###############################
    print("\n--- Running Counterfactual Analysis on BALANCED ---")

    # Seleziono le features più importanti del Random Forest addestrato solo su embeddings
    importances = vemb_model.feature_importances_
    top_n_emb_idx = np.argsort(importances)[::-1][:N_LEXIS]
    
    # Dataset Solo top N embeddings
    X_emb_top_n = X_emb[:, top_n_emb_idx]
    
    # Dataset Balanced: top N embeddings + N Lexis Nexis
    X_balanced = np.concatenate([X_emb_top_n, X_lexis.values], axis=1)
    print(f"Setup: Selecting top {N_LEXIS} embeddings to match {N_LEXIS} Lexis Nexis features.")
    print(f"Balanced X: {X_balanced.shape}")

    # Scale balanced features before KNN (top-N embeddings vs LexisNexis integer counts)
    scaler_knn_bal = StandardScaler()
    X_balanced_scaled = scaler_knn_bal.fit_transform(X_balanced)

    balanced_model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    # Use cross-val predictions for TP identification to avoid data leakage
    y_pred_bal = cross_val_predict(balanced_model, X_balanced_scaled, y_labels, cv=5)
    balanced_model.fit(X_balanced_scaled, y_labels)  # fit on full data for neighbor queries and importance

    mask_h_bal = (y_pred_bal == 0)
    tp_idx_bal = np.where((y_labels == 1) & (y_pred_bal == 1))[0]

    if np.sum(mask_h_bal) > 0 and len(tp_idx_bal) > 0:
        knn_bal = NearestNeighbors(n_neighbors=K).fit(X_balanced_scaled[mask_h_bal])

        run_counterfactual_pipeline(
            target_indices=tp_idx_bal,
            X_std=X_balanced_scaled,
            healthy_mask=mask_h_bal,
            all_ids=final_ids,
            knn_model=knn_bal,
            df_ts=df_ts,
            plotting_func=plot_combined_analysis,
            save_dir=out_balanced,
            analysis_type="balanced",
            static_data=X_lexis,
            lexis_name=lexis_name,
            analysis_name="balanced",
            scaler=scaler
        )
    else:
        print("Skipping Balanced: No healthy neighbors or no TP found.")

    ###############################
    # PLot features importance
    ###############################
    print("\n--- Computing features importance ---")
    datasets = [X_emb, X_combo, X_balanced]
    models = [vemb_model, combo_model, balanced_model]
    plot_importance_precalculated(models, datasets, lexis_name, y_labels)

    print("\nAll tasks completed.")