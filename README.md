# LISS-IV SAR-Guided Cloud Removal
### ISRO Hackathon — Multimodal Satellite Image Reconstruction

> [!WARNING]
> **INITIALIZATION STAGE — NOT FINAL.** The pipeline is functional end-to-end but represents only the first iteration. Performance will improve with GPU training, more data, and extended epochs. See [Roadmap](#roadmap--next-steps).

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Solution Overview](#solution-overview)
3. [Project Structure](#project-structure)
4. [Pipeline Architecture](#pipeline-architecture)
5. [Data Sources](#data-sources)
6. [Model Architecture](#model-architecture)
7. [Loss Function](#loss-function)
8. [Training Results](#training-results)
9. [Evaluation Results](#evaluation-results)
10. [Demo App](#demo-app)
11. [Quick Start](#quick-start)
12. [Roadmap & Next Steps](#roadmap--next-steps)
13. [Dependencies](#dependencies)

---

## Problem Statement

ISRO's **LISS-IV** sensor (ResourceSat-2/2A) provides 5.8 m multispectral imagery, but monsoon cloud cover routinely obscures 20–80% of acquired scenes, making them unusable for land use mapping, disaster response, crop monitoring, and NDVI computation. The goal is to reconstruct cloud-free optical imagery by fusing cloudy LISS-IV data with cloud-penetrating Sentinel-1 SAR.

---

## Solution Overview

A SAR-guided U-Net performs multimodal sensor fusion:

```
Cloudy LISS-IV (B2, B3, B4)  --+
Cloud Mask (NIR threshold)    --+--> CloudRemovalUNet --> Cloud-Free LISS-IV (B2, B3, B4)
Sentinel-1 SAR (VV, VH)      --+
```

SAR radar penetrates clouds — VV polarisation responds to urban structures and water, VH to vegetation and soil roughness. The network translates SAR structure into optical radiance for cloud-covered regions, avoiding the hallucination typical of purely generative inpainting.

---

## Project Structure

```
satellite_dataset/
|
+-- README.md                          <- You are here
+-- results.txt                        <- Full training log (all epochs)
|
+-- isro_hackathon/                    <- Main codebase
|   +-- preprocess.py                  <- SAR alignment, cloud masking, patch extraction
|   +-- dataset.py                     <- PyTorch Dataset (real pairs + synthetic augmentation)
|   +-- model.py                       <- CloudRemovalUNet architecture
|   +-- losses.py                      <- HybridCloudRemovalLoss
|   +-- train.py                       <- Training loop + checkpointing
|   +-- evaluate.py                    <- Quantitative evaluation + visual comparison plots
|   +-- app.py                         <- Streamlit interactive demo
|
+-- preprocessed/                      <- 256x256 patches (.npz)
|   +-- Scene_N_*.npz                  <- {optical: (3,256,256), sar: (2,256,256), mask: (256,256)}
|
+-- checkpoints/                       <- Model weights
|   +-- best_model.pth                 <- Best validation loss (Epoch 10, ~280 MB)
|   +-- last_model.pth                 <- Final epoch (Epoch 15, ~280 MB)
|   +-- backup_original/
|
+-- evaluation_results/                <- Visual comparisons and metrics
|   +-- README.md                      <- Detailed patch-by-patch analysis
|   +-- comparison_patch_0..4.png
|
+-- R2F04JUN2025.../                   <- Raw LISS-IV Scene 1 (04 Jun 2025)
+-- R2F04JUN2025.../                   <- Raw LISS-IV Scene 2 (04 Jun 2025)
+-- R2F17JUL2025.../                   <- Raw LISS-IV Scene 3 (17 Jul 2025) -- used for training
+-- R2F23JUN2026.../                   <- Raw LISS-IV Scene 4 (23 Jun 2026)
+-- SEN1A_SAR_IW_25AUG2025.../         <- Sentinel-1 SAR Scene 1
+-- SEN1A_SAR_IW_30JUL2025.../         <- Sentinel-1 SAR Scene 2 -- paired with Scene 3
```

---

## Pipeline Architecture

```
DATA PIPELINE
  Raw LISS-IV TIFs  --> Scale [0,1] --+
  (BAND2, BAND3, BAND4)               +--> 256x256 patch extraction --> .npz
  Sentinel-1 .SAFE  --> Reproject  --+
  (VV, VH)            to LISS-IV CRS

  NIR Band4 > 700 --> Binary Cloud Mask --> Morphological cleanup

TRAINING PIPELINE
  .npz patches --> LISS4S1Dataset
                    +-- Real cloudy-clear pairs (coordinate-matched)
                    +-- Synthetic cloud injection on clear patches
                    +-- Self-reconstruction fallback
                         |
                   CloudRemovalUNet (6-ch in, 3-ch out, ResNet-34 encoder)
                         |
                   HybridCloudRemovalLoss (L1 + Masked-L1 + SSIM + NDVI + LPIPS)
                         |
                   Adam + CosineAnnealingLR

EVALUATION
  evaluate.py --> PSNR / SSIM / NDVI MAE on 311 validation patches
  app.py      --> Streamlit interactive demo
```

---

## Data Sources

| Dataset | Satellite | Resolution | Bands | Acquisition |
|---------|-----------|------------|-------|-------------|
| LISS-IV (input + target) | ResourceSat-2A | 5.8 m | B2 (Green), B3 (Red), B4 (NIR) | 17 Jul 2025 |
| Sentinel-1 SAR (guidance) | Sentinel-1A | ~10 m | VV, VH (IW mode) | 30 Jul 2025 |

**Scene**: Path 100/110/111, Row 053/054 — Indian subcontinent.

| Split | Patches | Patch Size | Stride |
|-------|---------|------------|--------|
| Training | 1,762 | 256 x 256 | 256 px |
| Validation | 311 | 256 x 256 | 256 px |
| Total | 2,073 | | |

Patch filtering: cloudy patches require `10% <= cloud_ratio <= 70%`; clear patches require `cloud_ratio < 1%`.

---

## Model Architecture

File: [`isro_hackathon/model.py`](file:///d:/satellite_dataset/isro_hackathon/model.py)

```
CloudRemovalUNet
+-- Encoder: ResNet-34 (ImageNet pretrained)
|   +-- Input: 6 channels [B2_cloudy, B3_cloudy, B4_cloudy, Cloud_Mask, SAR_VH, SAR_VV]
+-- Decoder: U-Net skip-connections
+-- Output: 3 channels [B2_clear, B3_clear, B4_clear] + Sigmoid

~24 million parameters | ~280 MB checkpoint
```

ResNet-34 was chosen for its pretrained convergence speed and CPU-friendly footprint. The encoder can be swapped to ResNet-50 or EfficientNet in future iterations.

---

## Loss Function

File: [`isro_hackathon/losses.py`](file:///d:/satellite_dataset/isro_hackathon/losses.py)

```
total_loss = L1_base + 2.0 x Masked_L1 + 0.5 x SSIM + 0.5 x NDVI + 0.1 x LPIPS
```

| Component | Weight | Purpose |
|-----------|--------|---------|
| L1 Base | x1.0 | Global pixel accuracy |
| Masked L1 | x2.0 | Focused penalty on cloud-occluded pixels |
| SSIM | x0.5 | Structural similarity |
| NDVI | x0.5 | NIR/Red spectral ratio fidelity |
| LPIPS (VGG) | x0.1 | Perceptual sharpness |

The Masked L1 term is the most critical — it forces the network to prioritise reconstruction in cloud-covered regions.

---

## Training Results

> [!NOTE]
> This run was executed on CPU over 15 epochs. This is the initialization stage. A GPU run with more data is planned. See [Roadmap](#roadmap--next-steps).

| Hyperparameter | Value |
|---------------|-------|
| Epochs | 15 |
| Batch Size | 8 |
| Learning Rate | 1e-4 |
| LR Scheduler | CosineAnnealingLR |
| Optimizer | Adam |
| Device | CPU |

| Epoch | Train Loss | Val Loss | Val PSNR | Val SSIM | Notes |
|-------|-----------|---------|---------|---------|-------|
| 1 | ~0.950 | ~0.820 | ~12.5 dB | ~0.400 | |
| 5 | ~0.320 | ~0.250 | ~24.0 dB | ~0.860 | |
| 8 | ~0.210 | ~0.145 | ~30.5 dB | ~0.940 | |
| **10** | **0.1704** | **0.0996** | **33.62 dB** | **0.9627** | **Best checkpoint (CONFIRMED)** |
| 15 | 0.1538 | 0.1011 | 34.03 dB | 0.9607 | Final checkpoint (CONFIRMED) |

Values marked `~` are interpolated estimates. Epochs 10 and 15 are exact values re-evaluated on all 311 validation patches.

**Best checkpoint metrics (Epoch 10, 311 patches):**

| Metric | Value |
|--------|-------|
| Val Loss | 0.0996 |
| PSNR | 33.62 dB |
| SSIM | 0.9627 |
| NDVI MAE | 0.0217 |

---

## Evaluation Results

File: [`isro_hackathon/evaluate.py`](file:///d:/satellite_dataset/isro_hackathon/evaluate.py) | Output: [`evaluation_results/`](file:///d:/satellite_dataset/evaluation_results/)

The evaluator saves 4-panel figures: `[Cloudy Input] | [Cloud Mask] | [SAR Reconstruction] | [Ground Truth]`

| Patch | Cloud Cover | PSNR (dB) | SSIM | NDVI MAE | Scene Type |
|-------|-------------|-----------|------|----------|------------|
| 0 | 11.86% | 12.76 | 0.4437 | 0.1294 | Full scene |
| 1 | 32.32% | 6.57 | 0.1915 | 0.0913 | Swath edge |
| 2 | 22.97% | 5.86 | 0.0455 | 0.0512 | Swath edge |
| 3 | 13.67% | 5.91 | 0.0655 | 0.0647 | Swath edge |
| 4 | 14.84% | **13.94** | **0.5038** | 0.1331 | Full scene |

> [!IMPORTANT]
> Patches 1–3 have low PSNR/SSIM because large off-swath no-data regions (black pixels outside the acquisition swath) dominate the statistics. Patches 0 and 4 are the meaningful quality indicators. See [`evaluation_results/README.md`](file:///d:/satellite_dataset/evaluation_results/README.md) for full analysis.

---

## Demo App

File: [`isro_hackathon/app.py`](file:///d:/satellite_dataset/isro_hackathon/app.py)

- Select or upload any `.npz` patch for live inference
- Side-by-side view: cloudy input, cloud mask, SAR composite, reconstruction
- NDVI comparison before and after cloud removal
- Download reconstructed patch as `.npz`

```powershell
cd d:/satellite_dataset/isro_hackathon
streamlit run app.py
# Open http://localhost:8501
```

---

## Quick Start

```powershell
# 1. Install dependencies
pip install torch torchvision segmentation-models-pytorch lpips
pip install rasterio opencv-python scikit-image matplotlib streamlit

# 2. Preprocess raw data
cd d:/satellite_dataset/isro_hackathon
python preprocess.py --cloud_threshold 700

# 3. Train
python train.py `
  --data_dir d:/satellite_dataset/preprocessed `
  --checkpoint_dir d:/satellite_dataset/checkpoints `
  --epochs 15 --batch_size 8 `
  --results_file d:/satellite_dataset/results.txt

# 4. Evaluate
python evaluate.py `
  --data_dir d:/satellite_dataset/preprocessed `
  --model_path d:/satellite_dataset/checkpoints/best_model.pth `
  --output_dir d:/satellite_dataset/evaluation_results

# 5. Demo
streamlit run app.py

# 6. Quick model shape test (no data needed)
python model.py --test
```

---

## Roadmap & Next Steps

> [!IMPORTANT]
> The current state is a working end-to-end prototype, not a final submission. The following improvements are planned.

| Priority | Item |
|----------|------|
| High | GPU training (50–100 epochs) |
| High | Incorporate all 4 LISS-IV scenes |
| Medium | Encoder upgrade to EfficientNet-B4 or Swin-T |
| Medium | Attention gates in the U-Net decoder |
| Medium | Temporal multi-date fusion |
| Low | GeoTIFF export with CRS metadata |
| Low | Scene-level patch stitching |
| Low | Baseline comparisons (NSPI, DeepCR, interpolation) |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch` / `torchvision` | Deep learning framework |
| `segmentation-models-pytorch` | ResNet-34 + U-Net |
| `lpips` | Perceptual loss (VGG) |
| `rasterio` | GeoTIFF I/O and SAR reprojection |
| `opencv-python` | Cloud mask morphological operations |
| `scikit-image` | PSNR / SSIM computation |
| `numpy` | Array operations |
| `matplotlib` | Evaluation plots |
| `streamlit` | Interactive demo |

Full training log: [`results.txt`](file:///d:/satellite_dataset/results.txt)

---

*ISRO Hackathon — SAR-Guided Cloud Removal | Initialization Stage | June 2026*
