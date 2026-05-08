import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import random
import time
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
from data_utils import (
    load_self_supervised_data, 
    create_sequences, 
    TimeSeriesDataset
)
from models import PretrainingTransformer
from masking_utils import apply_masking_to_batch


# For reproducibility
torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)
random.seed(config.RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.RANDOM_SEED)
MODEL_SAVE_PATH = "./models/transformer_pretrain_mae.pth"


def create_figures_directory():
    """Create figures directory if it doesn't exist."""
    figures_dir = os.path.join("figures", "mae")
    os.makedirs(figures_dir, exist_ok=True)
    return figures_dir


def plot_loss_curves(train_losses, val_losses, current_epoch, save_dir):
    """Create and save loss curves plot."""
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss', marker='o', markersize=3)
    
    if val_losses and len(val_losses) > 0:
        plt.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss', marker='s', markersize=3)
        plt.legend()
        plt.title(f'Training and Validation Loss - Epoch {current_epoch}')
    else:
        plt.title(f'Training Loss - Epoch {current_epoch}')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, 'loss_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Loss plot saved to: {plot_path}")


def save_loss_data(train_losses, val_losses, save_dir):
    """Save loss data to a text file for backup."""
    loss_data_path = os.path.join(save_dir, 'loss_data.txt')
    
    with open(loss_data_path, 'w') as f:
        f.write("Epoch,Train_Loss,Val_Loss\n")
        for i, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses)):
            f.write(f"{i+1},{train_loss:.6f},{val_loss:.6f}\n")
    
    print(f"Loss data saved to: {loss_data_path}")


def compute_reconstruction_loss(output, numerical_target, token_mask_for_loss, numerical_criterion):
    """
    Compute reconstruction loss for numerical features only.

    Args:
        output: dict with a 'numerical' key containing the reconstructed numerical features
        numerical_target: [batch_size, seq_len, num_numerical_features]
        token_mask_for_loss: [batch_size, seq_len] - True for tokens to compute loss on
        numerical_criterion: MSELoss for numerical features

    Returns:
        total_loss: scalar MSE loss over the masked numerical tokens
    """
    # 1. Numerical reconstruction loss
    numerical_reconstruction = output['numerical']  # [B, S, num_feat]
    
    # Expand mask to match feature dimension
    expanded_loss_mask = token_mask_for_loss.unsqueeze(-1).expand_as(numerical_reconstruction)
    
    masked_reconstruction = numerical_reconstruction[expanded_loss_mask]
    masked_target = numerical_target[expanded_loss_mask]
    
    if masked_reconstruction.numel() > 0:
        numerical_loss = numerical_criterion(masked_reconstruction, masked_target)
    else:
        numerical_loss = torch.tensor(0.0, device=numerical_target.device)
    total_loss = numerical_loss
    
    return total_loss


def train_epoch(model, dataloader, optimizer, numerical_criterion,
                current_epoch, device, clip_norm, scheduler=None):
    """Training loop for one epoch."""
    model.train()
    total_loss = 0
    total_numerical_loss = 0
    num_batches = 0

    for numerical_seq, padding_mask in dataloader:
        numerical_seq = numerical_seq.to(device) 
        padding_mask = padding_mask.to(device)

        # Create a masked version of the input AND the loss mask
        masked_numerical_input, token_mask_for_loss = apply_masking_to_batch(numerical_seq, 
                                                                             padding_mask, 
                                                                             current_epoch
                                                                            )
        
        optimizer.zero_grad()
        
        # Forward pass: Pass the MASKED data to the model
        output = model(masked_numerical_input, src_padding_mask=padding_mask)
        
        # Compute loss: Compare model output against the ORIGINAL, UNMASKED data
        loss = compute_reconstruction_loss(
            output, 
            numerical_seq,
            token_mask_for_loss, 
            numerical_criterion
        )
        
        if loss > 0:
            loss.backward()
            if clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            
            total_loss += loss.item()
        
        num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    return avg_loss


def evaluate_epoch(model, dataloader, numerical_criterion, current_epoch, device):
    """Evaluation loop for one epoch."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for numerical_seq, padding_mask in dataloader:
            numerical_seq = numerical_seq.to(device)
            padding_mask = padding_mask.to(device)
            
            # Create a masked version of the input AND the loss mask
            masked_numerical_input, token_mask_for_loss = apply_masking_to_batch(numerical_seq, 
                                                                                 padding_mask, 
                                                                                 current_epoch
                                                                                )

            # Forward pass: Pass the MASKED data to the model
            output = model(masked_numerical_input, src_padding_mask=padding_mask)
            
            # Compute loss
            loss = compute_reconstruction_loss(
                output, 
                numerical_seq,
                token_mask_for_loss, 
                numerical_criterion 
            )
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    
    return avg_loss


def main():
    print(f"Using device: {config.DEVICE}")
    
    # Create figures directory
    figures_dir = create_figures_directory()
    print(f"Plots will be saved to: {figures_dir}")

    # 1. Load and Prepare Data
    pretrain_df = load_self_supervised_data()
    
    sequences_data, padding_masks, _, _ = create_sequences(
        pretrain_df, 
        config.PRETRAINING_FEATURES,
        max_seq_len=config.MAX_SEQ_LENGTH
    )

    if not sequences_data:
        print("No sequences created from pretraining data. Exiting.")
        return

    num_samples = len(sequences_data)
    if num_samples < 2:
        print("Not enough samples for train/val split during pretraining. Min 2 required.")
        if num_samples == 1:
            print("Training on a single sample. No validation will be performed.")
            train_indices = [0]
            val_indices = []
        else:
            return
    else:
        val_size_fraction = 0.1
        val_count = max(1, int(num_samples * val_size_fraction))
        train_count = num_samples - val_count
        if train_count == 0:
            train_count = num_samples
            val_count = 0
            print("Warning: Not enough samples for a validation set, using all for training.")

        indices = list(range(num_samples))
        random.shuffle(indices)
        train_indices = indices[:train_count]
        val_indices = indices[train_count:] if val_count > 0 else []

    pretrain_train_sequences_data = [sequences_data[i] for i in train_indices]
    pretrain_train_padding_masks = [padding_masks[i] for i in train_indices]
    
    train_dataset = TimeSeriesDataset(pretrain_train_sequences_data, pretrain_train_padding_masks)
    train_dataloader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
        num_workers=2, pin_memory=True if config.DEVICE == 'cuda' else False
    )
    
    print(f"Pretraining with {len(train_dataset)} train samples.")

    val_dataloader = None
    if val_indices:
        pretrain_val_sequences_data = [sequences_data[i] for i in val_indices]
        pretrain_val_padding_masks = [padding_masks[i] for i in val_indices]
        val_dataset = TimeSeriesDataset(pretrain_val_sequences_data, pretrain_val_padding_masks)
        val_dataloader = DataLoader(
            val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, 
            num_workers=2, pin_memory=True if config.DEVICE == 'cuda' else False
        )
        print(f"Using {len(val_dataset)} validation samples.")
    else:
        print("No validation samples will be used.")

    # 2. Initialize Model, Optimizer, Criteria
    model = PretrainingTransformer(
        num_numerical_features=len(config.NUMERICAL_FEATURES),
        d_model=config.D_MODEL,
        n_heads=config.N_HEADS,
        num_encoder_layers=config.NUM_ENCODER_LAYERS,
        dim_feedforward=config.DIM_FEEDFORWARD,
        dropout=config.DROPOUT_RATE,
        max_seq_len=config.MAX_SEQ_LENGTH
    ).to(config.DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model initialized with {total_params:,} trainable parameters.")

    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    
    # Loss functions
    numerical_criterion = nn.MSELoss(reduction='mean')

    # Learning rate scheduler
    num_train_steps_per_epoch = len(train_dataloader)
    num_total_train_steps = config.NUM_EPOCHS * num_train_steps_per_epoch
    num_warmup_steps = config.LR_WARMUP_EPOCHS * num_train_steps_per_epoch

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0, float(num_total_train_steps - current_step) / float(max(1, num_total_train_steps - num_warmup_steps))
        )
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda) if num_total_train_steps > 0 else None

    # 3. Training Loop
    best_val_loss = float('inf')
    epochs_no_improve = 0
    patience = 10
    min_epochs = 20
    
    train_losses = []
    val_losses = []

    print("\nStarting pretraining with full feature reconstruction...")
    print("=" * 70)
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        start_time = time.time()
        
        # Training
        train_loss = train_epoch(
            model, 
            train_dataloader, 
            optimizer, 
            numerical_criterion, 
            epoch, 
            config.DEVICE, 
            config.CLIP_GRAD_NORM, 
            scheduler
        )
        train_losses.append(train_loss)
        
        # Validation
        if val_dataloader:
            val_loss = evaluate_epoch(
                model, 
                val_dataloader, 
                numerical_criterion, 
                epoch, 
                config.DEVICE
            )
            val_losses.append(val_loss)
        else:
            print("WARNING: No validation set — using train loss for early stopping. Results may not reflect generalization.")
            val_loss = train_loss
            val_losses.append(val_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        epoch_duration = time.time() - start_time

        # Print progress
        print(f"Epoch {epoch:3d}/{config.NUM_EPOCHS} | "
              f"Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | "
              f"LR: {current_lr:.1e} | Time: {epoch_duration:.1f}s")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Best loss improved! Model saved.")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and val_dataloader and epoch >= min_epochs:
                print(f"Early stopping after {patience} epochs with no improvement.")
                break
        
        # Create and save loss plot after each epoch
        plot_loss_curves(train_losses, val_losses, epoch, figures_dir)
        
        # Save loss data every 10 epochs
        if epoch % 10 == 0:
            save_loss_data(train_losses, val_losses, figures_dir)
        
        print("-" * 70)
    
    # Final save
    save_loss_data(train_losses, val_losses, figures_dir)
    
    print("\n" + "=" * 70)
    print("PRETRAINING COMPLETED")
    print("=" * 70)
    if val_dataloader:
        print(f"Best validation loss: {best_val_loss:.4f}")
        best_epoch = val_losses.index(best_val_loss) + 1
        print(f"Best epoch: {best_epoch}")
    else:
        print(f"Final training loss: {train_loss:.4f}")
    print(f"Model saved at: {MODEL_SAVE_PATH}")
    print(f"Loss curves saved in: {figures_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()