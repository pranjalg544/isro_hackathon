import os
import argparse
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import LISS4S1Dataset
from model import CloudRemovalUNet
from losses import compute_ndvi
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for evaluation: {device}")
    
    # 1. Load dataset
    print("Loading validation dataset...")
    val_dataset = LISS4S1Dataset(args.data_dir, mode="val", split_ratio=args.split_ratio)
    if len(val_dataset) == 0:
        print("Validation dataset is empty.")
        return
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 2. Load model checkpoint
    print("Loading model checkpoint...")
    model = CloudRemovalUNet(encoder_name=args.encoder, encoder_weights=None)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Metrics tracking
    psnrs = []
    ssims = []
    ndvi_maes = []
    
    os.makedirs(args.output_dir, exist_ok=True)
    print("Starting evaluation...")
    
    # We will save the first 5 patches for visual comparison
    visual_save_count = 5
    
    with torch.no_grad():
        for idx, (opt_cloudy, sar, mask, opt_clear) in enumerate(val_loader):
            opt_cloudy = opt_cloudy.to(device)
            sar = sar.to(device)
            mask = mask.to(device)
            opt_clear = opt_clear.to(device)
            
            # Forward pass
            pred = model(opt_cloudy, mask, sar)
            
            # Calculate numerical metrics (convert to numpy)
            pred_np = np.clip(pred[0].cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
            clear_np = np.clip(opt_clear[0].cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
            cloudy_np = np.clip(opt_cloudy[0].cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
            mask_np = mask[0, 0].cpu().numpy()
            
            # 1. PSNR & SSIM
            psnr_val = compute_psnr(clear_np, pred_np, data_range=1.0)
            ssim_val = compute_ssim(clear_np, pred_np, channel_axis=2, data_range=1.0)
            
            psnrs.append(psnr_val)
            ssims.append(ssim_val)
            
            # 2. NDVI MAE
            pred_ndvi = compute_ndvi(pred)[0].cpu().numpy()
            clear_ndvi = compute_ndvi(opt_clear)[0].cpu().numpy()
            ndvi_mae = np.mean(np.abs(clear_ndvi - pred_ndvi))
            ndvi_maes.append(ndvi_mae)
            
            # Save visual results for the first few patches
            if idx < visual_save_count:
                fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                
                # Title
                fig.suptitle(f"Patch {idx} | PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f} | NDVI MAE: {ndvi_mae:.4f}", fontsize=12)
                
                # Plots
                # LISS-IV uses RGB bands mapped from channels 0, 1, 2. Let's plot them as RGB
                # Since LISS-IV is typically B2 (Green), B3 (Red), B4 (NIR):
                # Channel 0: Green, Channel 1: Red, Channel 2: NIR.
                # To plot a false-color or pseudo-color RGB:
                # We can map Red = Channel 1 (Red), Green = Channel 0 (Green), Blue = 0.5 * (Channel 0 + Channel 1) to make it look natural
                # Or just plot standard RGB approximation: Channel 1, Channel 0, and a composite Blue.
                # Let's map it as: Red=Channel 1, Green=Channel 0, Blue=Channel 0 (approximate representation)
                rgb_cloudy = np.stack([cloudy_np[:,:,1], cloudy_np[:,:,0], cloudy_np[:,:,0]*0.8], axis=2)
                rgb_clear = np.stack([clear_np[:,:,1], clear_np[:,:,0], clear_np[:,:,0]*0.8], axis=2)
                rgb_pred = np.stack([pred_np[:,:,1], pred_np[:,:,0], pred_np[:,:,0]*0.8], axis=2)
                
                # Clip to [0, 1]
                rgb_cloudy = np.clip(rgb_cloudy, 0.0, 1.0)
                rgb_clear = np.clip(rgb_clear, 0.0, 1.0)
                rgb_pred = np.clip(rgb_pred, 0.0, 1.0)
                
                axes[0].imshow(rgb_cloudy)
                axes[0].set_title("Cloudy Input (LISS-IV)")
                axes[0].axis('off')
                
                axes[1].imshow(mask_np, cmap='gray')
                axes[1].set_title("Generated Cloud Mask")
                axes[1].axis('off')
                
                axes[2].imshow(rgb_pred)
                axes[2].set_title("SAR-Guided Reconstruction")
                axes[2].axis('off')
                
                axes[3].imshow(rgb_clear)
                axes[3].set_title("Ground Truth (Clear Date)")
                axes[3].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(args.output_dir, f"comparison_patch_{idx}.png"), dpi=150)
                plt.close()
                
    print("\n================ EVALUATION SUMMARY ================")
    print(f"Total evaluated patches: {len(psnrs)}")
    print(f"Average PSNR:           {np.mean(psnrs):.2f} dB")
    print(f"Average SSIM:           {np.mean(ssims):.4f}")
    print(f"Average NDVI MAE:       {np.mean(ndvi_maes):.4f}")
    print(f"Visual comparisons saved to directory: {args.output_dir}")
    print("====================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="d:/satellite_dataset/preprocessed")
    parser.add_argument("--model_path", type=str, default="d:/satellite_dataset/checkpoints/best_model.pth")
    parser.add_argument("--output_dir", type=str, default="d:/satellite_dataset/evaluation_results")
    parser.add_argument("--split_ratio", type=float, default=0.85)
    parser.add_argument("--encoder", type=str, default="resnet34")
    args = parser.parse_args()
    
    evaluate(args)
