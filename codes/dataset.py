import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class LISS4S1Dataset(Dataset):
    def __init__(self, data_dir, mode="train", split_ratio=0.8, transform=None):
        self.data_dir = data_dir
        self.mode = mode
        self.transform = transform
        
        # Load all patch files
        self.patch_files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        
        # Parse files to separate clear and cloudy
        self.clear_files = []
        self.cloudy_files = []
        
        # Dictionary to look up clear patches by coordinate and scene ID
        # Coordinates key: (path_row, i, j) -> filepath
        self.clear_lookup = {}
        
        for f in self.patch_files:
            basename = os.path.basename(f)
            parts = basename.split("_patch_")
            if len(parts) < 2:
                continue
            scene_prefix = parts[0] # e.g. Scene_2_Path111_Row054_04Jun2025
            coords_and_type = parts[1].replace(".npz", "").split("_")
            if len(coords_and_type) < 3:
                continue
            i, j = int(coords_and_type[0]), int(coords_and_type[1])
            patch_type = coords_and_type[2]
            
            # Extract path_row (e.g. Path111_Row054)
            path_row = "unknown"
            for p in scene_prefix.split("_"):
                if "Path" in p or "Row" in p:
                    if path_row == "unknown":
                        path_row = p
                    else:
                        path_row += "_" + p
            
            if patch_type == "clear":
                self.clear_files.append(f)
                self.clear_lookup[(path_row, i, j)] = f
            elif patch_type == "cloudy":
                self.cloudy_files.append((f, path_row, i, j))
                
        # Split files into train / val
        # To prevent spatial leakage, we split by file list index or spatial coordinate
        # For simplicity, we split sorted files
        num_clear = len(self.clear_files)
        num_cloudy = len(self.cloudy_files)
        
        if mode == "train":
            self.train_clear_files = self.clear_files[:int(num_clear * split_ratio)]
            self.train_cloudy_files = self.cloudy_files[:int(num_cloudy * split_ratio)]
        else:
            self.train_clear_files = self.clear_files[int(num_clear * split_ratio):]
            self.train_cloudy_files = self.cloudy_files[int(num_cloudy * split_ratio):]
            
        # Collect all masks from cloudy files to use as templates for synthetic clouds
        self.mask_templates = []
        for f, _, _, _ in self.cloudy_files:
            try:
                data = np.load(f)
                self.mask_templates.append(data['mask'])
            except Exception:
                pass
                
        if len(self.mask_templates) == 0:
            # Fallback mask (just a simple circular mask in the center)
            fallback = np.zeros((256, 256), dtype=np.uint8)
            cv2 = None
            try:
                import cv2
                cv2.circle(fallback, (128, 128), 64, 1, -1)
            except ImportError:
                fallback[64:192, 64:192] = 1
            self.mask_templates.append(fallback)
            
        # Compile final sample list
        # A sample is either:
        # 1. A real cloudy patch paired with a clear patch from another date (if available)
        # 2. A clear patch with synthetic cloud injection
        self.samples = []
        
        # Strategy A: Real cloudy-clear pairs
        files_to_use = self.train_cloudy_files if mode == "train" else self.train_cloudy_files
        for f, path_row, i, j in files_to_use:
            # Search for a clear patch with same coordinates in the same Path/Row
            matched_clear = None
            for key, val in self.clear_lookup.items():
                if key[0] == path_row and key[1] == i and key[2] == j:
                    matched_clear = val
                    break
            
            if matched_clear:
                self.samples.append({
                    'type': 'real_pair',
                    'cloudy_path': f,
                    'clear_path': matched_clear
                })
            else:
                # If no real clear patch, we can use synthetic cloud on a clear patch, or self-reconstruct
                self.samples.append({
                    'type': 'self_reconstruct',
                    'cloudy_path': f
                })
                
        # Strategy B: Synthetic cloud on clear patches (to augment data)
        clear_files_to_use = self.train_clear_files if mode == "train" else self.train_clear_files
        for f in clear_files_to_use:
            self.samples.append({
                'type': 'synthetic',
                'clear_path': f
            })
            
        print(f"Dataset mode={mode}: Total samples={len(self.samples)} (Real pairs: {sum(1 for s in self.samples if s['type'] == 'real_pair')}, Synthetic: {sum(1 for s in self.samples if s['type'] == 'synthetic')})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_info = self.samples[idx]
        
        if sample_info['type'] == 'real_pair':
            # Load real cloudy patch
            cloudy_data = np.load(sample_info['cloudy_path'])
            clear_data = np.load(sample_info['clear_path'])
            
            optical_cloudy = cloudy_data['optical'] # (3, 256, 256)
            sar = cloudy_data['sar']             # (2, 256, 256)
            mask = cloudy_data['mask']           # (256, 256)
            
            optical_clear = clear_data['optical']   # (3, 256, 256)
            
        elif sample_info['type'] == 'synthetic':
            # Load clear patch
            clear_data = np.load(sample_info['clear_path'])
            optical_clear = clear_data['optical'] # (3, 256, 256)
            sar = clear_data['sar']             # (2, 256, 256)
            
            # Select random mask template
            mask_idx = np.random.randint(0, len(self.mask_templates))
            mask = self.mask_templates[mask_idx] # (256, 256)
            
            # Inject synthetic cloud into optical channels
            # Blend original with bright cloud color (e.g. random value 0.7 - 1.0)
            cloud_intensity = np.random.uniform(0.7, 1.0, size=(3, 1, 1)).astype(np.float32)
            # Expand mask dimensions to (1, 256, 256)
            mask_expanded = np.expand_dims(mask, axis=0)
            
            optical_cloudy = optical_clear * (1 - mask_expanded) + cloud_intensity * mask_expanded
            
        else: # self_reconstruct
            cloudy_data = np.load(sample_info['cloudy_path'])
            optical_cloudy = cloudy_data['optical']
            sar = cloudy_data['sar']
            mask = cloudy_data['mask']
            
            # Target is the same (model learns to copy clear regions)
            optical_clear = optical_cloudy
            
        # Ensure mask is (1, 256, 256)
        if len(mask.shape) == 2:
            mask = np.expand_dims(mask, axis=0)
            
        # Convert to torch tensors
        optical_cloudy = torch.tensor(optical_cloudy, dtype=torch.float32)
        sar = torch.tensor(sar, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32)
        optical_clear = torch.tensor(optical_clear, dtype=torch.float32)
        
        # Apply random data augmentation (flips)
        if self.mode == "train":
            # Horizontal flip
            if np.random.random() > 0.5:
                optical_cloudy = torch.flip(optical_cloudy, dims=[2])
                sar = torch.flip(sar, dims=[2])
                mask = torch.flip(mask, dims=[2])
                optical_clear = torch.flip(optical_clear, dims=[2])
            # Vertical flip
            if np.random.random() > 0.5:
                optical_cloudy = torch.flip(optical_cloudy, dims=[1])
                sar = torch.flip(sar, dims=[1])
                mask = torch.flip(mask, dims=[1])
                optical_clear = torch.flip(optical_clear, dims=[1])
                
        return optical_cloudy, sar, mask, optical_clear

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run a test script to check dataset loading")
    args = parser.parse_args()
    
    if args.test:
        data_dir = "d:/satellite_dataset/preprocessed"
        if not os.path.exists(data_dir):
            print(f"Data directory {data_dir} does not exist. Run preprocess.py first.")
        else:
            dataset = LISS4S1Dataset(data_dir, mode="train")
            if len(dataset) > 0:
                opt_cloudy, sar, mask, opt_clear = dataset[0]
                print(f"Dataset test successful!")
                print(f"  Cloudy optical shape: {opt_cloudy.shape}, dtype: {opt_cloudy.dtype}")
                print(f"  SAR shape: {sar.shape}, dtype: {sar.dtype}")
                print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}")
                print(f"  Clear optical shape: {opt_clear.shape}, dtype: {opt_clear.dtype}")
            else:
                print("Dataset is empty. Verify that preprocessing generated patches.")
