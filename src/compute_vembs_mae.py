"""Python script for extracting embeddings from a pretrained Transformer-based model using mean pooling on time series data."""

import os
import pickle
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
import config
from models import PretrainingTransformer
from data_utils import (
    load_self_supervised_data, 
    create_sequences, 
    TimeSeriesDataset
)


class EmbeddingExtractor(nn.Module):
    """
    Wrapper around pretrained transformer to extract embeddings using Mean Pooling.
    """
    def __init__(self, pretrained_model):
        super().__init__()
        self.transformer = pretrained_model
        
        # Freeze the pretrained model
        for param in self.transformer.parameters():
            param.requires_grad = False
    
    def forward(self, numerical_src, src_padding_mask=None):
        """
        Extract embeddings from the pretrained transformer using Mean Pooling.
        
        Returns:
            embeddings: [batch_size, d_model] - sequence-level embeddings
        """
        # Get the transformer encoder output (before reconstruction head)
        x = self.transformer.input_embedding(numerical_src)
        x = self.transformer.pos_encoder(x)
        
        if src_padding_mask is not None:
            transformer_padding_mask = ~src_padding_mask
        else:
            transformer_padding_mask = None
            
        encoder_output = self.transformer.transformer_encoder(
            x, src_key_padding_mask=transformer_padding_mask
        )
        # encoder_output shape: [batch_size, seq_len, d_model]
        
        # Pool the sequence to get a single embedding per company (MEAN POOLING ONLY)
        if src_padding_mask is not None:
            # Only average over valid (non-padded) positions
            mask_expanded = src_padding_mask.unsqueeze(-1).expand_as(encoder_output)
            masked_output = encoder_output * mask_expanded.float()
            # Avoid division by zero by clamping the denominator
            sum_mask = src_padding_mask.sum(dim=1, keepdim=True).float()
            embeddings = masked_output.sum(dim=1) / torch.clamp(sum_mask, min=1e-9)
        else:
            embeddings = encoder_output.mean(dim=1)
        
        return embeddings


def extract_embeddings_for_dataset(model_path, data_path=None, batch_size=64):
    """
    Extract embeddings for the entire dataset using a pretrained model (Mean Pooling).
    """
    print(f"Loading pretrained model from: {model_path}")
    
    # Load pretrained model
    model = PretrainingTransformer(
        num_numerical_features=len(config.NUMERICAL_FEATURES),
        d_model=config.D_MODEL,
        n_heads=config.N_HEADS,
        num_encoder_layers=config.NUM_ENCODER_LAYERS,
        dim_feedforward=config.DIM_FEEDFORWARD,
        dropout=config.DROPOUT_RATE,
        max_seq_len=config.MAX_SEQ_LENGTH
    )
    
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE, weights_only=True))
    model = model.to(config.DEVICE)
    model.eval()
    
    # Create embedding extractor (defaults to mean pooling logic inside)
    embedding_extractor = EmbeddingExtractor(model)
    
    # Load and prepare data
    if data_path is None:
        data_path = config.PREPROCESSED_SELF_SUPERVISED_DATA_PATH
    
    df_processed = load_self_supervised_data(data_path)
    
    sequences_data, padding_masks, company_ids, temporal_info = create_sequences(
        df_processed, 
        config.PRETRAINING_FEATURES,
        max_seq_len=config.MAX_SEQ_LENGTH,
        truncate_strategy='recent'
    )
    
    dataset = TimeSeriesDataset(sequences_data, padding_masks, temporal_info)
    # shuffle=False is required — company_ids are aligned to batches by index
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    assert dataloader.dataset is not None  # sanity
    # Enforce no shuffle so company_ids align correctly with batch order
    
    # Extract embeddings
    all_embeddings = []
    all_company_ids = []
    
    print("Extracting embeddings (Strategy: MEAN)...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
        
            if len(batch) == 3:
                numerical_seq, padding_mask, temporal_seq = batch
            else:
                numerical_seq, padding_mask = batch
            
            numerical_seq = numerical_seq.to(config.DEVICE)
            padding_mask = padding_mask.to(config.DEVICE)
            
            # Extract embeddings
            embeddings = embedding_extractor(numerical_seq, padding_mask)
            all_embeddings.append(embeddings.cpu().numpy())
            
            # Track which companies these embeddings correspond to
            batch_start = i * batch_size
            batch_end = min((i + 1) * batch_size, len(company_ids))
            batch_company_ids = company_ids[batch_start:batch_end]
            all_company_ids.extend(batch_company_ids)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} batches...")
    
    # Combine all embeddings
    embeddings_matrix = np.vstack(all_embeddings)
    
    print(f"Extracted embeddings shape: {embeddings_matrix.shape}")
    print(f"Total companies: {len(all_company_ids)}")
    
    return embeddings_matrix, all_company_ids


def save_embeddings(embeddings, company_ids, save_path):
    """
    Save embeddings and company IDs for later use.
    """
    folder_path = os.path.dirname(save_path)
    
    if folder_path:
        os.makedirs(folder_path, exist_ok=True)
    
    embedding_data = {
        'embeddings': embeddings,
        'company_ids': company_ids,
        'config': {
            'd_model': config.D_MODEL,
            'max_seq_length': config.MAX_SEQ_LENGTH,
            'features': config.PRETRAINING_FEATURES,
            'pooling': 'mean'
        }
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(embedding_data, f)
    
    print(f"Embeddings saved to: {save_path}")


if __name__ == '__main__':
    # Example usage
    model_path = "./models/transformer_pretrain_mae.pth"
    strategy = 'mean'
    
    print(f"\n=== Extracting embeddings with {strategy} pooling ===")

     # --- Process TRAIN data for embeddings ---
    print("\n--- Processing TRAIN data ---")
    train_data_path = os.path.join("..", "datasets", "financial-fm", "train_data_v1.csv")
    train_embeddings, train_company_ids = extract_embeddings_for_dataset(
        model_path=model_path,
        data_path=train_data_path
    )
    train_save_path = os.path.join("..", "datasets", "financial-fm", "vembs", f"train_embeddings_{strategy}.pkl")
    save_embeddings(train_embeddings, train_company_ids, train_save_path)

            
    # --- Process TEST data for embeddings ---
    test_data_path = os.path.join("..", "datasets", "financial-fm", "test_data_v1.csv")
    test_embeddings, company_ids = extract_embeddings_for_dataset(
        model_path=model_path,
        data_path=test_data_path
    )
    
    # Save embeddings
    test_save_path = os.path.join("..", "datasets", "financial-fm", "vembs", f"test_embeddings_{strategy}.pkl")
    save_embeddings(test_embeddings, company_ids, test_save_path)