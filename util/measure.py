import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim


def transfer_display_window(img, data_type, MIN_B=-1024, MAX_B=3072, cut_min=-160, cut_max=240):
    img = img * (MAX_B - MIN_B) + MIN_B
    img[img < cut_min] = cut_min
    img[img > cut_max] = cut_max
    img = 255 * (img - cut_min) / (cut_max - cut_min)
    return img


def transfer_calculate_window(img, MIN_B=-1024, MAX_B=3072, cut_min=-1000, cut_max=1000):
    img = img * (MAX_B - MIN_B) + MIN_B
    img[img < cut_min] = cut_min
    img[img > cut_max] = cut_max
    img = 255 * (img - cut_min) / (cut_max - cut_min)
    return img


def compute_measure(y, pred):
    """Preserve the original windowing and per-image metric conventions."""
    y = transfer_calculate_window(y).squeeze()
    pred = transfer_calculate_window(pred).squeeze()
    psnr =  compute_PSNR(pred, y)
    ssim = compute_SSIM(pred, y)
    rmse = compute_RMSE(pred, y)
    return psnr, ssim, rmse


def compute_MSE(img1, img2):
    return ((img1 / 1.0 - img2 / 1.0) ** 2).mean()


def compute_RMSE(img1, img2):
    img1 = img1 / 255.0 * 2000.0
    img2 = img2 / 255.0 * 2000.0
    return torch.sqrt(compute_MSE(img1, img2)).item()


def compute_PSNR(img1, img2):
    """Use the target maximum as the peak, matching the original experiments."""
    mse = torch.mean((img1 - img2) ** 2)
    max_pixel = img2.max()
    psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return psnr.item()


def compute_SSIM(img1, img2):
    """Use the prediction range for compatibility with the original implementation."""
    ssim_s = ssim(img1.cpu().numpy(), img2.cpu().numpy(), data_range=np.max(img1.cpu().numpy()) - np.min(img1.cpu().numpy()))
    return ssim_s
