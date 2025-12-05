"""
Training script for Garbage Classification System
"""

# Fix OpenMP library conflict on Windows
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, CosineAnnealingWarmRestarts
import time
import numpy as np
from tqdm import tqdm
from model import create_model
from data_utils import get_dataloaders
from losses import FocalLoss, LabelSmoothingCrossEntropy
from config import (
    NUM_CLASSES, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, MIN_LEARNING_RATE,
    MODEL_SAVE_PATH, DATA_DIR, USE_FOCAL_LOSS, FOCAL_LOSS_GAMMA,
    USE_LABEL_SMOOTHING, LABEL_SMOOTHING, USE_GRADIENT_CLIPPING, MAX_GRAD_NORM,
    USE_COSINE_SCHEDULER, EARLY_STOPPING_PATIENCE
)


def train_epoch(model, train_loader, criterion, optimizer, device, use_gradient_clipping=True, max_grad_norm=1.0, epoch=0, total_epochs=0, use_amp=False, scaler=None):
    """
    Train the model for one epoch.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        use_gradient_clipping: Whether to clip gradients
        max_grad_norm: Maximum gradient norm
        epoch: Current epoch number
        total_epochs: Total number of epochs
        
    Returns:
        Average loss and accuracy for the epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Create progress bar
    pbar = tqdm(
        enumerate(train_loader),
        total=len(train_loader),
        desc=f'Epoch [{epoch+1}/{total_epochs}] [Train]',
        ncols=100,
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
    )
    
    for batch_idx, (images, labels) in pbar:
        images = images.to(device, non_blocking=True)  # non_blocking for faster GPU transfer
        labels = labels.to(device, non_blocking=True)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if use_amp and scaler is not None:
            from torch.cuda.amp import autocast
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            # Backward pass with scaling
            scaler.scale(loss).backward()
            
            # Gradient clipping
            if use_gradient_clipping:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard forward and backward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if use_gradient_clipping:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        current_acc = 100 * correct / total
        current_loss = running_loss / (batch_idx + 1)
        pbar.set_postfix({
            'Loss': f'{current_loss:.4f}',
            'Acc': f'{current_acc:.2f}%',
            'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device, epoch=0, total_epochs=0):
    """
    Validate the model.
    
    Args:
        model: The model to validate
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to run on
        epoch: Current epoch number
        total_epochs: Total number of epochs
        
    Returns:
        Average loss and accuracy
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Create progress bar
    pbar = tqdm(
        val_loader,
        total=len(val_loader),
        desc=f'Epoch [{epoch+1}/{total_epochs}] [Val]  ',
        ncols=100,
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
    )
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(device, non_blocking=True)  # non_blocking for faster GPU transfer
            labels = labels.to(device, non_blocking=True)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            current_acc = 100 * correct / total if total > 0 else 0
            current_loss = running_loss / (batch_idx + 1) if batch_idx >= 0 else 0
            pbar.set_postfix({
                'Loss': f'{current_loss:.4f}',
                'Acc': f'{current_acc:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def train():
    """
    Main training function.
    """
    try:
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # GPU optimization settings
        use_amp = False  # Automatic Mixed Precision
        scaler = None  # Initialize scaler as None
        if device.type == 'cuda':
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name}")
            print(f"GPU Memory: {gpu_memory:.2f} GB")
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"cuDNN Version: {torch.backends.cudnn.version()}")
            
            # Enable cuDNN benchmark for faster training (if input size is fixed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False  # Faster, but less reproducible
            
            # Enable mixed precision training for faster training (if supported)
            if hasattr(torch.cuda, 'amp') and torch.cuda.is_available():
                use_amp = True
                from torch.cuda.amp import GradScaler
                scaler = GradScaler()
                print("✓ Mixed Precision Training (AMP) enabled for faster training")
            
            # Clear GPU cache
            torch.cuda.empty_cache()
            print(f"GPU Memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        else:
            print("⚠️  GPU not available. Training will be slower on CPU.")
            print("   Consider using a machine with CUDA-capable GPU for faster training.")
        
        # Load data
        print("\n" + "="*60)
        print("Loading data...")
        print("="*60)
        train_loader, val_loader, class_weights, class_to_idx, idx_to_class, dataset_classes = get_dataloaders(
            data_dir=DATA_DIR,
            batch_size=BATCH_SIZE
        )
    except Exception as e:
        print(f"Error during initialization: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Move class weights to device
    class_weights = class_weights.to(device)
    print(f"\nClass weights loaded and moved to {device}")
    
    # Create model
    print("\n" + "="*60)
    print("Creating model...")
    print("="*60)
    model = create_model(num_classes=NUM_CLASSES, pretrained=True, device=device)
    
    # Define loss function (Focal Loss takes priority if both are enabled)
    if USE_FOCAL_LOSS:
        # Calculate alpha from class weights (normalize to sum to 1)
        alpha = class_weights / class_weights.sum()
        criterion = FocalLoss(alpha=alpha, gamma=FOCAL_LOSS_GAMMA, reduction='mean')
        print(f"\nLoss function: Focal Loss (gamma={FOCAL_LOSS_GAMMA}) with class weights")
    elif USE_LABEL_SMOOTHING:
        criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING, weight=class_weights)
        print(f"\nLoss function: Label Smoothing CrossEntropy (smoothing={LABEL_SMOOTHING}) with class weights")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"\nLoss function: CrossEntropyLoss with class weights")
    
    # Define optimizer with weight decay for regularization
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    print(f"Optimizer: AdamW (lr={LEARNING_RATE}, weight_decay=1e-4)")
    
    # Learning rate scheduler
    if USE_COSINE_SCHEDULER:
        scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=MIN_LEARNING_RATE)
        print(f"Scheduler: CosineAnnealingLR (T_max={NUM_EPOCHS}, eta_min={MIN_LEARNING_RATE})")
    else:
        scheduler = StepLR(optimizer, step_size=7, gamma=0.1)
        print(f"Scheduler: StepLR (step_size=7, gamma=0.1)")
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    best_val_acc = 0.0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    patience_counter = 0  # For early stopping
    
    start_time = time.time()
    
    # Overall progress bar for epochs
    epoch_pbar = tqdm(range(NUM_EPOCHS), desc='Training Progress', ncols=100, position=0, leave=True)
    
    for epoch in epoch_pbar:
        epoch_start = time.time()
        
        epoch_pbar.set_description(f'Epoch [{epoch + 1}/{NUM_EPOCHS}]')
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_gradient_clipping=USE_GRADIENT_CLIPPING,
            max_grad_norm=MAX_GRAD_NORM,
            epoch=epoch,
            total_epochs=NUM_EPOCHS,
            use_amp=use_amp,
            scaler=scaler
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device,
            epoch=epoch,
            total_epochs=NUM_EPOCHS
        )
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store metrics
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Print epoch summary
        epoch_time = time.time() - epoch_start
        
        # Update epoch progress bar
        epoch_pbar.set_postfix({
            'Train Acc': f'{train_acc:.2f}%',
            'Val Acc': f'{val_acc:.2f}%',
            'Best': f'{best_val_acc:.2f}%',
            'Time': f'{epoch_time:.1f}s'
        })
        
        # Print detailed summary (less verbose with progress bars)
        if (epoch + 1) % 5 == 0 or epoch == 0 or val_acc > best_val_acc:
            print(f"\n{'='*60}")
            print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] Summary:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"  Learning Rate: {current_lr:.6f}")
            print(f"  Time: {epoch_time:.2f}s")
            print(f"{'='*60}")
        
        # Save best model and early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0  # Reset patience counter
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'class_weights': class_weights.cpu(),
                'class_to_idx': class_to_idx,  # Save class mapping
                'idx_to_class': idx_to_class,
                'dataset_classes': dataset_classes,  # Save actual class order used during training
            }, MODEL_SAVE_PATH)
            print(f"  ✓ Best model saved! (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping triggered! No improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                print(f"  Best validation accuracy: {best_val_acc:.2f}%")
                break
    
    total_time = time.time() - start_time
    
    # Final summary
    print("\n" + "="*60)
    print("Training Completed!")
    print("="*60)
    print(f"Total training time: {total_time / 60:.2f} minutes ({total_time / 3600:.2f} hours)")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {MODEL_SAVE_PATH}")
    
    # GPU memory summary
    if device.type == 'cuda':
        print(f"\nGPU Memory Usage:")
        print(f"  Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        print(f"  Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        torch.cuda.empty_cache()
    
    # Print final metrics
    print("\nFinal Metrics:")
    print(f"  Final Train Accuracy: {train_accs[-1]:.2f}%")
    print(f"  Final Val Accuracy: {val_accs[-1]:.2f}%")
    print(f"  Final Train Loss: {train_losses[-1]:.4f}")
    print(f"  Final Val Loss: {val_losses[-1]:.4f}")


if __name__ == "__main__":
    train()

