import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

class CloudRemovalUNet(nn.Module):
    def __init__(self, encoder_name="resnet34", encoder_weights="imagenet"):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=6,  # 3 optical + 1 mask + 2 SAR
            classes=3       # 3 optical output (RGB)
        )
        
    def forward(self, optical, mask, sar):
        # inputs shapes: 
        # optical: (batch, 3, 256, 256)
        # mask: (batch, 1, 256, 256)
        # sar: (batch, 2, 256, 256)
        x = torch.cat([optical, mask, sar], dim=1) # Shape: (batch, 6, 256, 256)
        out = self.unet(x)
        # Sigmoid to keep output in [0, 1] matching our normalized input
        return torch.sigmoid(out)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run a shape test on the model")
    args = parser.parse_args()
    
    if args.test:
        print("Testing CloudRemovalUNet forward pass...")
        model = CloudRemovalUNet(encoder_weights=None) # No download for speed test
        
        # Fake input batch of size 2
        opt = torch.randn(2, 3, 256, 256)
        mask = torch.randn(2, 1, 256, 256)
        sar = torch.randn(2, 2, 256, 256)
        
        output = model(opt, mask, sar)
        print("Model forward pass successful!")
        print(f"Input optical shape: {opt.shape}")
        print(f"Input mask shape: {mask.shape}")
        print(f"Input SAR shape: {sar.shape}")
        print(f"Output shape: {output.shape}")
        assert output.shape == opt.shape, "Output shape mismatch!"
