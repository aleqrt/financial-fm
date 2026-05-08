import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import config


def load_self_supervised_data(file_path=config.PREPROCESSED_SELF_SUPERVISED_DATA_PATH):
    """
    Loads the preprocessed self-supervised data CSV.
    """
    print(f"Loading preprocessed self-supervised data from: {file_path}")
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data. Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Basic check for expected columns
        if not config.ID_COLUMN in df.columns or not config.YEAR_COLUMN in df.columns:
            raise ValueError(f"ID column '{config.ID_COLUMN}' or Year column '{config.YEAR_COLUMN}' not found in CSV.")
        for feat_col in config.PRETRAINING_FEATURES:
            if not feat_col in df.columns:
                 raise ValueError(f"Expected feature column '{feat_col}' not found in CSV.")
        
        # Verify temporal structure
        verify_temporal_structure(df)
        
        return df
    except FileNotFoundError:
        print(f"Error: Data file not found at {file_path}. Please check the path in config.py.")
        raise
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


def verify_temporal_structure(df, id_col=config.ID_COLUMN, year_col=config.YEAR_COLUMN):
    """
    Verifies that the temporal structure of the data is correct.
    """
    print("\n=== Temporal Structure Verification ===")
    
    # Check unique years
    unique_years = sorted(df[year_col].unique())
    print(f"Available years: {unique_years}")
    print(f"Year range: {min(unique_years)} to {max(unique_years)}")
    
    # Check for missing years in sequences
    grouped = df.groupby(id_col)
    companies_with_gaps = []
    sequence_lengths = []
    
    for company_id, group in grouped:
        company_years = sorted(group[year_col].unique())
        sequence_lengths.append(len(company_years))
        
        # Check for gaps in years
        if len(company_years) > 1:
            year_diffs = np.diff(company_years)
            if np.any(year_diffs > 1):
                companies_with_gaps.append(company_id)
    
    # Report statistics
    print(f"Total companies: {len(sequence_lengths)}")
    print(f"Sequence length statistics:")
    print(f"  Min: {min(sequence_lengths)}")
    print(f"  Max: {max(sequence_lengths)}")
    print(f"  Mean: {np.mean(sequence_lengths):.2f}")
    print(f"  Median: {np.median(sequence_lengths):.2f}")
    
    if companies_with_gaps:
        print(f"WARNING: {len(companies_with_gaps)} companies have gaps in their time series")
        print(f"Examples: {companies_with_gaps[:5]}")
    else:
        print("No gaps found in company time series")
    
    # Check if max sequence length in config is appropriate
    max_actual_length = max(sequence_lengths)
    if max_actual_length > config.MAX_SEQ_LENGTH:
        print(f"WARNING: Some sequences ({max_actual_length}) are longer than MAX_SEQ_LENGTH ({config.MAX_SEQ_LENGTH})")
        print(f"Consider increasing MAX_SEQ_LENGTH or truncating long sequences")
    else:
        print(f"MAX_SEQ_LENGTH ({config.MAX_SEQ_LENGTH}) is appropriate")


def create_sequences(df, feature_cols, id_col=config.ID_COLUMN, year_col=config.YEAR_COLUMN, 
                    max_seq_len=config.MAX_SEQ_LENGTH, truncate_strategy='recent'):
    """
    Groups data by company ID and creates sequences of yearly data.
    Maintains temporal order and provides options for handling long sequences.
    
    Args:
        truncate_strategy: 'recent' (keep most recent years), 'oldest' (keep oldest years), 
                          'middle' (keep middle years), or 'none' (pad/truncate to max_seq_len)
    """
    print(f"\n=== Creating Sequences ===")
    print(f"Truncation strategy: {truncate_strategy}")
    
    # Ensure temporal order
    df = df.sort_values(by=[id_col, year_col])
    grouped = df.groupby(id_col)
    
    all_sequences_data = []
    all_padding_masks = []
    all_company_ids = []
    all_temporal_info = []  # Store year information for verification

    numerical_feature_cols = [col for col in feature_cols if col in config.NUMERICAL_FEATURES]

    print(f"Numerical features: {numerical_feature_cols}")

    truncated_companies = 0
    
    for company_id, group in grouped:
        # Ensure group is sorted by year (should be from earlier sort, but double-check)
        group = group.sort_values(year_col)
        
        sequence_num_df = group[numerical_feature_cols]
        years = group[year_col].values
        
        current_seq_len = len(sequence_num_df)
        
        # Handle sequences longer than max_seq_len
        if current_seq_len > max_seq_len:
            truncated_companies += 1
            if truncate_strategy == 'recent':
                # Keep the most recent years
                sequence_num_df = sequence_num_df.iloc[-max_seq_len:]
                years = years[-max_seq_len:]
            elif truncate_strategy == 'oldest':
                # Keep the oldest years
                sequence_num_df = sequence_num_df.iloc[:max_seq_len]
                years = years[:max_seq_len]
            elif truncate_strategy == 'middle':
                # Keep middle years
                start_idx = (current_seq_len - max_seq_len) // 2
                end_idx = start_idx + max_seq_len
                sequence_num_df = sequence_num_df.iloc[start_idx:end_idx]
                years = years[start_idx:end_idx]
            
            current_seq_len = max_seq_len
        
        # Create padded sequences
        padded_sequence_num = np.zeros((max_seq_len, len(numerical_feature_cols)), dtype=np.float32)
        padded_sequence_num[:current_seq_len, :] = sequence_num_df.values
        
        # Create padding mask (True for valid data, False for padding)
        padding_mask = np.zeros(max_seq_len, dtype=bool)
        padding_mask[:current_seq_len] = True
        
        # Store temporal information for verification
        temporal_info = np.full(max_seq_len, -1, dtype=np.int32)  # -1 for padding
        temporal_info[:current_seq_len] = years
        
        all_sequences_data.append({'numerical': padded_sequence_num})
        all_padding_masks.append(padding_mask)
        all_company_ids.append(company_id)
        all_temporal_info.append(temporal_info)
    
    print(f"Created {len(all_sequences_data)} sequences")
    if truncated_companies > 0:
        print(f"Truncated {truncated_companies} companies with sequences longer than {max_seq_len}")
    
    # Verify temporal order in a sample
    verify_sequence_temporal_order(all_temporal_info[:5], all_company_ids[:5])
        
    return all_sequences_data, all_padding_masks, all_company_ids, all_temporal_info


def verify_sequence_temporal_order(temporal_info_list, company_ids):
    """
    Verify that sequences maintain temporal order.
    """
    print(f"\n=== Verifying Temporal Order (first 5 sequences) ===")
    
    for i, (temporal_info, company_id) in enumerate(zip(temporal_info_list, company_ids)):
        valid_years = temporal_info[temporal_info != -1]  # Exclude padding
        if len(valid_years) > 1:
            is_ordered = np.all(valid_years[:-1] < valid_years[1:])
            print(f"Company {company_id}: Years {valid_years} - {'✓ Ordered' if is_ordered else '✗ NOT ORDERED'}")
        else:
            print(f"Company {company_id}: Years {valid_years} - Single year")


class TimeSeriesDataset(Dataset):
    def __init__(self, sequences_data, padding_masks, temporal_info=None):
        self.sequences_data = sequences_data
        self.padding_masks = padding_masks
        self.temporal_info = temporal_info

    def __len__(self):
        return len(self.sequences_data)

    def __getitem__(self, idx):
        sequence_data = self.sequences_data[idx]
        numerical_seq = torch.tensor(sequence_data['numerical'], dtype=torch.float32)
        padding_mask = torch.tensor(self.padding_masks[idx], dtype=torch.bool)
        
        if self.temporal_info is not None:
            temporal_seq = torch.tensor(self.temporal_info[idx], dtype=torch.long)
            return numerical_seq, padding_mask, temporal_seq
        
        return numerical_seq, padding_mask
