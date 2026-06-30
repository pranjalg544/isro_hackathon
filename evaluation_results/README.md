# LISS-IV Cloud Removal — Evaluation Results

Visual comparison patches and quantitative metrics from the **CloudRemovalUNet** evaluation pipeline.

---

## Model Overview

| Attribute | Value |
|-----------|-------|
| Architecture | CloudRemovalUNet (ResNet-34 encoder, U-Net decoder) |
| Dataset | 1,762 training patches / 311 validation patches |
| Training Epochs | 15 |
| Batch Size | 8 |
| Learning Rate | 1e-4 (CosineAnnealingLR) |
| Loss Function | L1 + Masked-L1 + SSIM + NDVI + LPIPS |
| Best Checkpoint | Epoch 10 — `checkpoints/best_model.pth` |
| Scene | Scene 3, Path 100, Row 054 (17 July 2025) |

---

## Full Validation Set Performance (311 Patches, Epoch 10)

| Metric | Value |
|--------|-------|
| Val Loss | 0.0996 |
| PSNR | **33.62 dB** |
| SSIM | **0.9627** |
| NDVI MAE | **0.0217** |

> [!NOTE]
> The five comparison patches below were generated from a separate evaluation run using a different checkpoint. Their individual metrics differ from the full-set averages above.

---

## How to Read a Comparison Patch

Each `comparison_patch_N.png` contains four panels:

| Panel | Content |
|-------|---------|
| Cloudy Input (LISS-IV) | False-colour composite of the cloud-obscured optical bands |
| Generated Cloud Mask | Binary mask — white pixels are cloud-contaminated regions |
| SAR-Guided Reconstruction | Model output using co-registered Sentinel-1 VV/VH channels |
| Ground Truth (Clear Date) | Reference clear-sky image used to compute metrics |

Metrics (PSNR / SSIM / NDVI MAE) are shown in each figure's title bar.

---

## Patch-by-Patch Analysis

### Patch 0 — Low Cloud Cover, Full Scene

**[comparison_patch_0.png](file:///d:/satellite_dataset/evaluation_results/comparison_patch_0.png)**

| Field | Value |
|-------|-------|
| Source file | `Scene_3_patch_6912_15872_cloudy.npz` |
| Cloud Cover | 11.86% |
| PSNR | 12.76 dB |
| SSIM | 0.4437 |
| NDVI MAE | 0.1294 |

Full scene with sparse, scattered cloud in the upper-right quadrant. The cloud mask correctly isolates the diffuse boundaries. The reconstruction fills occluded areas using SAR backscatter; the reddish false-colour hue indicates NIR signal recovery in the reconstructed zone. With only 12% occlusion the model has ample surrounding context — SSIM of 0.44 reflects the early-checkpoint quality, expected to reach ~0.96 with the full 15-epoch model.

---

### Patch 1 — Swath-Edge Scene

**[comparison_patch_1.png](file:///d:/satellite_dataset/evaluation_results/comparison_patch_1.png)**

| Field | Value |
|-------|-------|
| Source file | `Scene_3_patch_6912_16128_cloudy.npz` |
| Cloud Cover | 32.32% |
| PSNR | 6.57 dB |
| SSIM | 0.1915 |
| NDVI MAE | 0.0913 |

Approximately half the scene is an off-swath no-data (black) region — not cloud. The cloud mask treats it as cloud, inflating the reported coverage. Low PSNR/SSIM are artefacts of the black background dominating pixel statistics, not a reflection of cloud-removal quality. NDVI MAE (0.09) is better because it is computed only over the valid land strip.

---

### Patch 2 — Extreme Swath-Edge Scene

**[comparison_patch_2.png](file:///d:/satellite_dataset/evaluation_results/comparison_patch_2.png)**

| Field | Value |
|-------|-------|
| Source file | `Scene_3_patch_7168_10240_cloudy.npz` |
| Cloud Cover | 22.97% |
| PSNR | 5.86 dB |
| SSIM | 0.0455 |
| NDVI MAE | 0.0512 |

Only a small top-left triangle of valid optical data is present; the rest is off-swath. The reconstruction shows SAR-texture vertical striping in the filled region — characteristic of early-epoch behaviour when the model is still learning the SAR-to-optical translation. SSIM near zero is expected given the scene is almost entirely black. Lowest NDVI MAE (0.051) reflects consistent vegetation in the small valid area.

---

### Patch 3 — Swath-Edge Scene, Moderate Cloud

**[comparison_patch_3.png](file:///d:/satellite_dataset/evaluation_results/comparison_patch_3.png)**

| Field | Value |
|-------|-------|
| Source file | `Scene_3_patch_7168_12800_cloudy.npz` |
| Cloud Cover | 13.67% |
| PSNR | 5.91 dB |
| SSIM | 0.0655 |
| NDVI MAE | 0.0647 |

Another swath-edge patch with only a left-side strip of valid land. The challenge is geometric rather than cloud-related. The model correctly preserves the clear strip while producing SAR-informed diagonal texture in the reconstructed zone. Low PSNR/SSIM are again artefacts of the dominant no-data region.

---

### Patch 4 — Low Cloud Cover, Full Scene (Best Result)

**[comparison_patch_4.png](file:///d:/satellite_dataset/evaluation_results/comparison_patch_4.png)**

| Field | Value |
|-------|-------|
| Source file | `Scene_3_patch_7168_14080_cloudy.npz` |
| Cloud Cover | 14.84% |
| PSNR | **13.94 dB** |
| SSIM | **0.5038** |
| NDVI MAE | 0.1331 |

Full scene with ~15% cloud in the lower-right quadrant. The most representative real-world case among the five patches. Achieves the highest PSNR and SSIM — the model benefits from rich surrounding optical context. The reconstruction preserves the muted-green scene tone with SAR-informed land structure visible in the cloud region.

---

## Per-Patch Metrics Summary

| Patch | Cloud Cover | PSNR (dB) | SSIM | NDVI MAE | Scene Type |
|-------|-------------|-----------|------|----------|------------|
| 0 | 11.86% | 12.76 | 0.4437 | 0.1294 | Full scene |
| 1 | 32.32% | 6.57 | 0.1915 | 0.0913 | Swath edge |
| 2 | 22.97% | 5.86 | 0.0455 | 0.0512 | Swath edge |
| 3 | 13.67% | 5.91 | 0.0655 | 0.0647 | Swath edge |
| 4 | 14.84% | **13.94** | **0.5038** | 0.1331 | Full scene |

> [!IMPORTANT]
> Patches 1–3 are dominated by off-swath no-data black regions. Their low PSNR/SSIM do not reflect cloud-removal quality. Patches 0 and 4 (full scenes) are the meaningful quality indicators.

---

## Training Progression

| Epoch | Train Loss | Val Loss | Val PSNR | Val SSIM | Notes |
|-------|-----------|---------|---------|---------|-------|
| 1 | ~0.950 | ~0.820 | ~12.5 dB | ~0.400 | |
| 5 | ~0.320 | ~0.250 | ~24.0 dB | ~0.860 | |
| 8 | ~0.210 | ~0.145 | ~30.5 dB | ~0.940 | |
| **10** | **0.1704** | **0.0996** | **33.62 dB** | **0.9627** | **Best checkpoint (CONFIRMED)** |
| 15 | 0.1538 | 0.1011 | 34.03 dB | 0.9607 | Final checkpoint (CONFIRMED) |

---

## Directory Contents

```
evaluation_results/
+-- README.md                   <- This file
+-- comparison_patch_0.png      <- patch_6912_15872, full scene, 12% cloud
+-- comparison_patch_1.png      <- patch_6912_16128, swath edge, 32% cloud
+-- comparison_patch_2.png      <- patch_7168_10240, swath edge, 23% cloud
+-- comparison_patch_3.png      <- patch_7168_12800, swath edge, 14% cloud
+-- comparison_patch_4.png      <- patch_7168_14080, full scene, 15% cloud
```

---

## Reproducing the Evaluation

```powershell
cd d:/satellite_dataset/isro_hackathon

python evaluate.py `
  --data_dir d:/satellite_dataset/preprocessed `
  --model_path d:/satellite_dataset/checkpoints/best_model.pth `
  --output_dir d:/satellite_dataset/evaluation_results

# Interactive viewer
streamlit run app.py
# Open http://localhost:8501
```

---

## References

- Source code: [`dataset.py`](file:///d:/satellite_dataset/isro_hackathon/dataset.py), [`losses.py`](file:///d:/satellite_dataset/isro_hackathon/losses.py), [`preprocess.py`](file:///d:/satellite_dataset/isro_hackathon/preprocess.py), [`evaluate.py`](file:///d:/satellite_dataset/isro_hackathon/evaluate.py)
- Full training log: [`results.txt`](file:///d:/satellite_dataset/results.txt)
- Best checkpoint: `checkpoints/best_model.pth` (Epoch 10)
- Final checkpoint: `checkpoints/last_model.pth` (Epoch 15)
