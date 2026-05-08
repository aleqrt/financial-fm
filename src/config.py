import os
import torch

RANDOM_SEED = 42

# --- Data Configuration ---
PREPROCESSED_SELF_SUPERVISED_DATA_PATH = os.path.join("..", "datasets", "financial-fm", "self_supervised_data.csv")

# Columns
ID_COLUMN = 'BvD_ID'
YEAR_COLUMN = 'year'
TARGET_COLUMN_DOWNSTREAM = 'D_fallite'

# Features for pretraining (excluding ID, year, and downstream target)
NUMERICAL_FEATURES = [
    'Employees', 'Intangible Assets', 'Tangible Assets', 
    'Inventories', 'Accounting Receivables', 'Cash and Cash Equivalents', 
    'Total Assets', 'Equity', 'Sales', 'Costs of Good Sold', 
    'Ebit', 'Financial Interests', 'Taxes', 'Net Income', 'Debt_tot'
]

# Ensure all features used for pretraining are listed here
PRETRAINING_FEATURES = NUMERICAL_FEATURES

# Max sequence length (number of years per company)
MAX_SEQ_LENGTH = 9

# --- Model Configuration ---
D_MODEL = 128  # Embedding dimension for the Transformer
N_HEADS = 2  # Number of attention heads
NUM_ENCODER_LAYERS = 1  # Number of Transformer encoder layers
DIM_FEEDFORWARD = 512  # Dimension of the feedforward network in Transformer
DROPOUT_RATE = 0.1  # Dropout rate
PATCH_LENGTH = 1 # Each year is a patch

# --- Pretraining Configuration ---
BATCH_SIZE = 64
NUM_EPOCHS = 30  # Total epochs for pretraining
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
LR_WARMUP_EPOCHS = int(NUM_EPOCHS * 0.05) # 5% of total epochs for warmup
CLIP_GRAD_NORM = 1.0 # Gradient clipping norm

# Progressive Masking Schedule
PHASE1_EPOCHS = 10  # Epochs 1-10
PHASE1_MASK_RATIO = 0.60

PHASE2_EPOCHS = 10 # Epochs 11-20
PHASE2_MASK_RATIO = 0.50

# Phase 3: Alternate (remaining epochs)
PHASE3_RANDOM_MASK_RATIO = 0.25
PHASE3_END_MASK_RATIO = 0.20

# --- Other Settings ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

