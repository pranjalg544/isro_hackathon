import os
import glob
import numpy as np
import cv2
import rasterio
from rasterio.warp import reproject, Resampling

def align_sar_to_lissiv(sar_path, ref_profile, ref_shape):
    """
    Reprojects and aligns a Sentinel-1 SAR band to match the LISS-IV reference grid using GCPs.
    """
    from rasterio.transform import from_gcps
    with rasterio.open(sar_path) as src:
        # Extract GCPs and GCP CRS
        gcp_list, gcp_crs = src.gcps
        if not gcp_list:
            src_crs = src.crs
            src_transform = src.transform
        else:
            src_crs = gcp_crs
            src_transform = from_gcps(gcp_list)
            
        # Destination array
        sar_aligned = np.zeros(ref_shape, dtype=np.float32)
        
        reproject(
            source=src.read(1),
            destination=sar_aligned,
            src_crs=src_crs,
            src_transform=src_transform,
            dst_crs=ref_profile['crs'],
            dst_transform=ref_profile['transform'],
            dst_shape=ref_shape,
            resampling=Resampling.bilinear
        )
        
    return sar_aligned

def generate_cloud_mask(nir_band, threshold=700):
    """
    Generates a binary cloud mask using NIR band thresholding.
    1 = cloud, 0 = clear.
    """
    mask = (nir_band > threshold).astype(np.uint8)
    # Apply morphological opening to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Morphological closing to fill holes in clouds
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def scale_optical(band_data):
    """ Scales LISS-IV optical bands (10-bit data) to [0, 1] using float32 """
    return np.clip(band_data.astype(np.float32) / 1023.0, 0.0, 1.0)

def scale_sar(sar_data, max_val=1000.0):
    """ Clips and scales SAR amplitude data to [0, 1] using float32 """
    return np.clip(sar_data.astype(np.float32) / max_val, 0.0, 1.0)

def extract_and_save_patches(optical_img, sar_img, mask_img, output_dir, prefix, patch_size=256, stride=256, max_patches_per_type=300):
    """
    Cuts large images into overlapping patches and saves them as .npz files.
    Caps the number of clear and cloudy patches to max_patches_per_type.
    """
    os.makedirs(output_dir, exist_ok=True)
    c, h, w = optical_img.shape
    
    clear_count = 0
    cloudy_count = 0
    count = 0
    
    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            opt_patch = optical_img[:, i:i+patch_size, j:j+patch_size]
            sar_patch = sar_img[:, i:i+patch_size, j:j+patch_size]
            mask_patch = mask_img[i:i+patch_size, j:j+patch_size]
            
            # Compute cloud coverage
            cloud_ratio = mask_patch.mean()
            
            # Label patches based on cloud cover
            if cloud_ratio < 0.01:
                if clear_count >= max_patches_per_type:
                    continue
                patch_type = "clear"
                clear_count += 1
            elif 0.10 <= cloud_ratio <= 0.70:
                if cloudy_count >= max_patches_per_type:
                    continue
                patch_type = "cloudy"
                cloudy_count += 1
            else:
                continue # Skip if too clear/too cloudy for training removal
                
            out_file = os.path.join(output_dir, f"{prefix}_patch_{i}_{j}_{patch_type}.npz")
            np.savez_compressed(
                out_file,
                optical=opt_patch,
                sar=sar_patch,
                mask=mask_patch
            )
            count += 1
            
    print(f"Extracted {count} patches for prefix {prefix} (Clear: {clear_count}, Cloudy: {cloudy_count})")


def preprocess_scene(liss_dir, sar_dir, output_dir, prefix, cloud_threshold=700):
    import gc
    print(f"\n--- Preprocessing Scene: {prefix} ---")
    
    # 1. Load LISS-IV Bands
    nested_dir = os.path.join(liss_dir, os.path.basename(liss_dir))
    b2_path = os.path.join(nested_dir, "BAND2.tif")
    b3_path = os.path.join(nested_dir, "BAND3.tif")
    b4_path = os.path.join(nested_dir, "BAND4.tif")
    
    if not (os.path.exists(b2_path) and os.path.exists(b3_path) and os.path.exists(b4_path)):
        print(f"Missing LISS-IV bands in {nested_dir}")
        return
        
    print("Loading and scaling LISS-IV bands...")
    with rasterio.open(b2_path) as src2:
        b2 = src2.read(1)
        ref_profile = src2.profile.copy()
        ref_shape = src2.shape
    b2_scaled = scale_optical(b2)
    del b2
    
    with rasterio.open(b3_path) as src3:
        b3 = src3.read(1)
    b3_scaled = scale_optical(b3)
    del b3
    
    with rasterio.open(b4_path) as src4:
        b4 = src4.read(1)
    b4_scaled = scale_optical(b4)
    
    optical_stacked = np.stack([b2_scaled, b3_scaled, b4_scaled], axis=0) # Shape: (3, H, W)
    del b2_scaled, b3_scaled, b4_scaled
    gc.collect()
    
    # 2. Generate Cloud Mask
    print("Generating cloud mask...")
    cloud_mask = generate_cloud_mask(b4, threshold=cloud_threshold)
    del b4
    gc.collect()
    
    # 3. Find and align Sentinel-1 SAR Bands
    print("Aligning Sentinel-1 SAR bands...")
    safe_folder = glob.glob(os.path.join(sar_dir, "*.SAFE"))
    if not safe_folder:
        print(f"No .SAFE folder found in {sar_dir}")
        return
    meas_dir = os.path.join(safe_folder[0], "measurement")
    vh_path = glob.glob(os.path.join(meas_dir, "*vh*"))[0]
    vv_path = glob.glob(os.path.join(meas_dir, "*vv*"))[0]
    
    vh_aligned = align_sar_to_lissiv(vh_path, ref_profile, ref_shape)
    vh_scaled = scale_sar(vh_aligned)
    del vh_aligned
    
    vv_aligned = align_sar_to_lissiv(vv_path, ref_profile, ref_shape)
    vv_scaled = scale_sar(vv_aligned)
    del vv_aligned
    gc.collect()
    
    sar_stacked = np.stack([vh_scaled, vv_scaled], axis=0) # Shape: (2, H, W)
    del vh_scaled, vv_scaled
    gc.collect()
    
    # 4. Patch Extraction
    print("Extracting and saving patches...")
    extract_and_save_patches(
        optical_stacked, 
        sar_stacked, 
        cloud_mask, 
        output_dir, 
        prefix
    )
    del optical_stacked, sar_stacked, cloud_mask
    gc.collect()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud_threshold", type=int, default=700, help="Threshold on LISS-IV NIR band for cloud mask")
    args = parser.parse_args()
    
    # Data paths
    data_dir = "d:/satellite_dataset"
    output_dir = os.path.join(data_dir, "preprocessed")
    
    # LISS-IV scenes
    liss_dirs = sorted(glob.glob(os.path.join(data_dir, "R2F*")))
    # SAR scenes
    sar_dirs = sorted(glob.glob(os.path.join(data_dir, "SEN1A*")))
    
    # We will map each LISS-IV scene to the SAR scene that overlaps it.
    # From our metadata analysis:
    # LISS-IV Scene 1, 2, 4 are covered by SAR Scene 1 (25AUG2025) and SAR Scene 2 (30JUL2025).
    # Let's map:
    # Scene 1, 2, 4 -> SAR Scene 1 (25AUG2025) - closest to the summer 2025 timeline
    # Scene 3 (17-JUL-2025) -> SAR Scene 2 (30-JUL-2025) - very close in time (only 13 days offset)
    
    mapping = [
        # (LISS-IV index, SAR index, Prefix name)
        (0, 0, "Scene_1_Path111_Row053_04Jun2025"),
        (1, 0, "Scene_2_Path111_Row054_04Jun2025"),
        (2, 1, "Scene_3_Path110_Row054_17Jul2025"),
        (3, 0, "Scene_4_Path111_Row054_23Jun2026")
    ]
    
    for l_idx, s_idx, prefix in mapping:
        if l_idx < len(liss_dirs) and s_idx < len(sar_dirs):
            preprocess_scene(
                liss_dirs[l_idx],
                sar_dirs[s_idx],
                output_dir,
                prefix,
                cloud_threshold=args.cloud_threshold
            )
        else:
            print(f"Mapping indices out of bounds: LISS-IV index {l_idx}, SAR index {s_idx}")
