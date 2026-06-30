import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import lpips

def gaussian(window_size, sigma):
    gauss = torch.Tensor([np.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            
            self.window = window
            self.channel = channel

        return 1.0 - _ssim(img1, img2, window, self.window_size, channel, self.size_average)

def compute_ndvi(optical_tensor):
    # optical_tensor shape: (batch, 3, H, W)
    # Channel mapping: index 1 is Red (Band 3), index 2 is NIR (Band 4)
    red = optical_tensor[:, 1, :, :]
    nir = optical_tensor[:, 2, :, :]
    return (nir - red) / (nir + red + 1e-8)

class NDVILoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        
    def forward(self, pred, target):
        pred_ndvi = compute_ndvi(pred)
        target_ndvi = compute_ndvi(target)
        return self.l1(pred_ndvi, target_ndvi)

class HybridCloudRemovalLoss(nn.Module):
    def __init__(self, lambda_l1_masked=2.0, lambda_ssim=0.5, lambda_perceptual=0.1, lambda_ndvi=0.5, use_cuda=False):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.ssim_loss = SSIMLoss()
        self.ndvi_loss = NDVILoss()
        
        # Load VGG LPIPS loss
        self.lpips = lpips.LPIPS(net='vgg', verbose=False).eval()
        if use_cuda:
            self.lpips = self.lpips.cuda()
            
        self.lambda_l1_masked = lambda_l1_masked
        self.lambda_ssim = lambda_ssim
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ndvi = lambda_ndvi
        
    def forward(self, pred, target, mask):
        # 1. Base L1 Loss (covers all pixels, copies clear areas)
        l1_base = self.l1(pred, target)
        
        # 2. Masked L1 Loss (focused heavily on cloudy areas)
        l1_masked = self.l1(pred * mask, target * mask)
        
        # 3. SSIM Loss (reconstruction structure)
        ssim_val = self.ssim_loss(pred, target)
        
        # 4. NDVI Loss (scientific/vegetation metric)
        ndvi_val = self.ndvi_loss(pred, target)
        
        # 5. Perceptual Loss (expects inputs rescaled to [-1, 1])
        pred_rescaled = pred * 2.0 - 1.0
        target_rescaled = target * 2.0 - 1.0
        lpips_val = self.lpips(pred_rescaled, target_rescaled).mean()
        
        # Combined loss
        total_loss = (
            l1_base +
            self.lambda_l1_masked * l1_masked +
            self.lambda_ssim * ssim_val +
            self.lambda_ndvi * ndvi_val +
            self.lambda_perceptual * lpips_val
        )
        
        return total_loss, {
            'l1_base': l1_base.item(),
            'l1_masked': l1_masked.item(),
            'ssim_loss': ssim_val.item(),
            'ndvi_loss': ndvi_val.item(),
            'lpips_loss': lpips_val.item()
        }

if __name__ == "__main__":
    print("Testing HybridCloudRemovalLoss forward pass...")
    loss_fn = HybridCloudRemovalLoss(use_cuda=False)
    
    pred = torch.rand(2, 3, 256, 256)
    target = torch.rand(2, 3, 256, 256)
    mask = torch.ones(2, 1, 256, 256) # All pixels cloudy
    
    total, dict_losses = loss_fn(pred, target, mask)
    print("Loss forward pass successful!")
    print(f"Total loss: {total.item():.4f}")
    for k, v in dict_losses.items():
        print(f"  {k}: {v:.4f}")
