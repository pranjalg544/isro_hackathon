import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import LISS4S1Dataset
from model import CloudRemovalUNet
from losses import HybridCloudRemovalLoss
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

# ──────────────────────────────────────────────────────────────
# Logging helper – prints to stdout AND optionally to a log file
# ──────────────────────────────────────────────────────────────
_log_file = None

def log(msg=""):
    """Print to stdout and mirror to the results file if set."""
    print(msg)
    if _log_file is not None:
        _log_file.write(msg + "\n")
        _log_file.flush()

def calculate_metrics(pred, target):
    """
    Computes average PSNR and SSIM for a batch of predictions and targets.
    Expects inputs of shape (batch, 3, H, W) in range [0, 1].
    """
    pred_np = pred.detach().cpu().numpy().transpose(0, 2, 3, 1)   # (batch, H, W, 3)
    target_np = target.detach().cpu().numpy().transpose(0, 2, 3, 1) # (batch, H, W, 3)
    
    psnrs = []
    ssims = []
    
    for p, t in zip(pred_np, target_np):
        # Clip to ensure valid range for metrics
        p = np.clip(p, 0.0, 1.0)
        t = np.clip(t, 0.0, 1.0)
        
        # Calculate PSNR (use data_range=1.0)
        psnrs.append(compute_psnr(t, p, data_range=1.0))
        # Calculate SSIM (channel_axis=2 for RGB images)
        ssims.append(compute_ssim(t, p, channel_axis=2, data_range=1.0))
        
    return np.mean(psnrs), np.mean(ssims)

def train(args):
    global _log_file

    # Open results file for logging if requested
    if args.results_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_file)), exist_ok=True)
        _log_file = open(args.results_file, "w", encoding="utf-8")
        log(f"Training Log – LISS-IV SAR-Guided Cloud Removal")
        log(f"=================================================")
        log(f"Arguments: {vars(args)}")
        log()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")
    
    # 1. Instantiate datasets and dataloaders
    log("Loading datasets...")
    train_dataset = LISS4S1Dataset(args.data_dir, mode="train", split_ratio=args.split_ratio)
    val_dataset = LISS4S1Dataset(args.data_dir, mode="val", split_ratio=args.split_ratio)
    
    if len(train_dataset) == 0:
        log("Error: Train dataset is empty! Make sure you run preprocess.py first.")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Instantiate model and loss function
    log("Instantiating model...")
    model = CloudRemovalUNet(encoder_name=args.encoder, encoder_weights="imagenet" if not args.test_run else None)
    model = model.to(device)
    
    use_cuda_for_loss = torch.cuda.is_available()
    criterion = HybridCloudRemovalLoss(
        lambda_l1_masked=args.lambda_l1_masked,
        lambda_ssim=args.lambda_ssim,
        lambda_perceptual=args.lambda_perceptual,
        lambda_ndvi=args.lambda_ndvi,
        use_cuda=use_cuda_for_loss
    )
    
    # 3. Instantiate optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")
    
    # 4. Training Loop
    log(f"Starting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_psnrs = []
        train_ssims = []
        
        for batch_idx, (opt_cloudy, sar, mask, opt_clear) in enumerate(train_loader):
            if args.test_run and batch_idx >= 2:
                break
            opt_cloudy = opt_cloudy.to(device)
            sar = sar.to(device)
            mask = mask.to(device)
            opt_clear = opt_clear.to(device)
            
            # Forward pass
            pred = model(opt_cloudy, mask, sar)
            
            # Loss computation
            loss, loss_dict = criterion(pred, opt_clear, mask)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Compute metrics
            try:
                p_val, s_val = calculate_metrics(pred, opt_clear)
                train_psnrs.append(p_val)
                train_ssims.append(s_val)
            except Exception:
                pass
                
            if batch_idx % 10 == 0:
                log(f"Epoch [{epoch}/{args.epochs}] Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f} (L1 base: {loss_dict['l1_base']:.4f}, Masked L1: {loss_dict['l1_masked']:.4f}, SSIM: {loss_dict['ssim_loss']:.4f}, NDVI: {loss_dict['ndvi_loss']:.4f}, LPIPS: {loss_dict['lpips_loss']:.4f})")
                
        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)
        avg_train_psnr = np.mean(train_psnrs) if train_psnrs else 0.0
        avg_train_ssim = np.mean(train_ssims) if train_ssims else 0.0
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        val_psnrs = []
        val_ssims = []
        
        with torch.no_grad():
            for val_idx, (opt_cloudy, sar, mask, opt_clear) in enumerate(val_loader):
                if args.test_run and val_idx >= 2:
                    break
                opt_cloudy = opt_cloudy.to(device)
                sar = sar.to(device)
                mask = mask.to(device)
                opt_clear = opt_clear.to(device)
                
                pred = model(opt_cloudy, mask, sar)
                loss, _ = criterion(pred, opt_clear, mask)
                val_loss += loss.item()
                
                try:
                    p_val, s_val = calculate_metrics(pred, opt_clear)
                    val_psnrs.append(p_val)
                    val_ssims.append(s_val)
                except Exception:
                    pass
                    
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        avg_val_psnr = np.mean(val_psnrs) if val_psnrs else 0.0
        avg_val_ssim = np.mean(val_ssims) if val_ssims else 0.0
        
        log(f"\n--- Epoch {epoch}/{args.epochs} Summary ---")
        log(f"  Train Loss: {avg_train_loss:.4f} | Train PSNR: {avg_train_psnr:.2f} dB | Train SSIM: {avg_train_ssim:.4f}")
        log(f"  Val Loss:   {avg_val_loss:.4f} | Val PSNR:   {avg_val_psnr:.2f} dB | Val SSIM:   {avg_val_ssim:.4f}")
        
        # Save checkpoints
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss
        }
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            log(f"  --> Saved new best checkpoint to {best_path}")
            
        # Save last model
        last_path = os.path.join(args.checkpoint_dir, "last_model.pth")
        torch.save(checkpoint, last_path)
        
        if args.test_run and epoch >= 1:
            log("Test run completed successfully!")
            break

    if _log_file is not None:
        log()
        log("=================================================")
        log("Training complete.")
        log(f"Best model saved at epoch with val_loss={best_val_loss:.6f}")
        _log_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="d:/satellite_dataset/preprocessed", help="Dir with preprocessed patches")
    parser.add_argument("--checkpoint_dir", type=str, default="d:/satellite_dataset/checkpoints", help="Dir to save checkpoints")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--split_ratio", type=float, default=0.85, help="Train/val split ratio")
    parser.add_argument("--encoder", type=str, default="resnet34", help="Encoder backbone")
    
    # Loss hyperparams
    parser.add_argument("--lambda_l1_masked", type=float, default=2.0)
    parser.add_argument("--lambda_ssim", type=float, default=0.5)
    parser.add_argument("--lambda_perceptual", type=float, default=0.1)
    parser.add_argument("--lambda_ndvi", type=float, default=0.5)
    
    parser.add_argument("--test_run", action="store_true", help="Run 1 epoch with no pretrained download for testing")
    parser.add_argument("--results_file", type=str, default=None, help="Path to save the full training log (e.g. results.txt)")
    args = parser.parse_args()
    
    train(args)
