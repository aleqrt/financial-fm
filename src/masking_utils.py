import torch
import numpy as np
import random
import config

def get_mask_indices_for_phase(current_epoch, seq_len, valid_data_len=None):
    """
    Determines the indices to be masked based on the current pretraining phase and epoch.
    Args:
        current_epoch (int): The current training epoch (1-indexed).
        seq_len (int): The total length of the sequence (config.MAX_SEQ_LENGTH).
        valid_data_len (int, optional): The actual number of non-padded items in the sequence.
                                         If None, assumes seq_len is the valid length.
    Returns:
        torch.Tensor: A boolean tensor of shape (seq_len,) where True indicates a masked position.
    """
    if valid_data_len is None:
        valid_data_len = seq_len
    
    if valid_data_len == 0: # Handle empty sequences if they somehow occur
        return torch.zeros(seq_len, dtype=torch.bool)

    masked_indices_list = [] # List of specific indices to mask

    # Phase 1: Random continuous masks
    if current_epoch <= config.PHASE1_EPOCHS:
        mask_ratio = config.PHASE1_MASK_RATIO
        num_masked_patches = int(valid_data_len * mask_ratio)
        if num_masked_patches == 0 and mask_ratio > 0 and valid_data_len > 0:
            num_masked_patches = 1
        
        if num_masked_patches > 0 and valid_data_len >= num_masked_patches:
            start_index = random.randint(0, valid_data_len - num_masked_patches)
            masked_indices_list = list(range(start_index, start_index + num_masked_patches))

    # Phase 2: Structured masks on the last segment
    elif current_epoch <= config.PHASE1_EPOCHS + config.PHASE2_EPOCHS:
        mask_ratio = config.PHASE2_MASK_RATIO
        num_masked_patches = int(valid_data_len * mask_ratio)
        if num_masked_patches == 0 and mask_ratio > 0 and valid_data_len > 0:
            num_masked_patches = 1
        
        if num_masked_patches > 0 and valid_data_len >= num_masked_patches:
            # Mask the last 'num_masked_patches' of the valid data
            masked_indices_list = list(range(valid_data_len - num_masked_patches, valid_data_len))

    # Phase 3: Alternate between random continuous and end-segment masks
    else:
        if current_epoch % 2 == 0:  # Alternate based on epoch number
            # Random continuous masks
            mask_ratio = config.PHASE3_RANDOM_MASK_RATIO
            num_masked_patches = int(valid_data_len * mask_ratio)
            if num_masked_patches == 0 and mask_ratio > 0 and valid_data_len > 0:
                num_masked_patches = 1
            
            if num_masked_patches > 0 and valid_data_len >= num_masked_patches:
                start_index = random.randint(0, valid_data_len - num_masked_patches)
                masked_indices_list = list(range(start_index, start_index + num_masked_patches))
        else:
            # End-segment masks
            mask_ratio = config.PHASE3_END_MASK_RATIO
            num_masked_patches = int(valid_data_len * mask_ratio)
            if num_masked_patches == 0 and mask_ratio > 0 and valid_data_len > 0:
                num_masked_patches = 1

            if num_masked_patches > 0 and valid_data_len >= num_masked_patches:
                masked_indices_list = list(range(valid_data_len - num_masked_patches, valid_data_len))
    
    # Convert list of indices to a boolean mask tensor
    boolean_mask = torch.zeros(seq_len, dtype=torch.bool)
    if masked_indices_list:
        boolean_mask[masked_indices_list] = True
        
    return boolean_mask


def apply_masking_to_batch(numerical_batch, padding_mask_batch, current_epoch):
    """
    Applies masking to a batch of data. This involves two steps:
    1.  Creating a corrupted version of the input where masked tokens are replaced 
        (e.g., with 0).
    2.  Creating a boolean mask to identify which tokens' reconstructions should be 
        included in the loss calculation.

    Args:
        numerical_batch (Tensor): [batch_size, seq_len, num_numerical_features]
        padding_mask_batch (Tensor): [batch_size, seq_len], True for valid data.
        current_epoch (int): Current training epoch.

    Returns:
        masked_numerical_input (Tensor): The corrupted numerical batch to be fed into the model.
        token_mask_for_loss (Tensor): [batch_size, seq_len], True for tokens whose loss should be computed.
    """
    batch_size, seq_len, _ = numerical_batch.shape
    device = numerical_batch.device # Use device from input tensor
    
    # Create copies to avoid modifying the original tensors which are needed for the loss target
    masked_numerical_input = numerical_batch.clone()
    
    batch_token_mask_for_loss = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

    for i in range(batch_size):
        actual_data_len = padding_mask_batch[i].sum().item() 
        
        if actual_data_len > 0:
            # Get a boolean mask indicating which sequence positions to hide
            sample_mask = get_mask_indices_for_phase(current_epoch, seq_len, actual_data_len).to(device)
            
            # 1. Corrupt the input tensors at the masked positions
            masked_numerical_input[i, sample_mask, :] = 0.0  # Zero out numerical features
            
            # 2. Define the mask for loss calculation (only on valid, non-padded data)
            batch_token_mask_for_loss[i] = sample_mask & padding_mask_batch[i]
            
    return masked_numerical_input, batch_token_mask_for_loss


