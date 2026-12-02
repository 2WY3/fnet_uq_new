# utilities/frequency_utils.py

import torch
import torch.nn.functional as F


def _fftshift_2d(x):
    return torch.fft.fftshift(x, dim=(-2, -1))


def _ifftshift_2d(x):
    return torch.fft.ifftshift(x, dim=(-2, -1))


def radial_frequency_grid(x):
    """
    x: [B, C, H, W]
    return: [1, 1, H, W], normalized radius in [0, 1]
    """
    _, _, h, w = x.shape
    fy = torch.fft.fftshift(
        torch.fft.fftfreq(h, d=1.0, device=x.device)
    ).view(1, 1, h, 1)

    fx = torch.fft.fftshift(
        torch.fft.fftfreq(w, d=1.0, device=x.device)
    ).view(1, 1, 1, w)

    d = torch.sqrt(fx ** 2 + fy ** 2)
    d = d / d.max().clamp_min(1e-12)
    return d


def gaussian_bandpass_mask(x, center=0.10, width=0.80, eps=1e-6):
    """
    FreeSeed-style Gaussian band-pass mask.

    center: d0, normalized inner radius
    width:  w, bandwidth
    """
    d = radial_frequency_grid(x)
    center = float(center)
    width = float(width)

    mask = torch.exp(-((d ** 2 - center ** 2) / (width * d + eps)) ** 2)
    return mask.to(dtype=x.dtype)


def gaussian_lowpass_mask(x, cutoff=0.25, order=4, eps=1e-6):
    """
    Smooth low-pass mask for FNet input.
    cutoff 越小，FNet 看到的越偏结构/低频。
    """
    d = radial_frequency_grid(x)
    cutoff = float(cutoff)
    mask = torch.exp(-0.5 * (d / (cutoff + eps)) ** order)
    return mask.to(dtype=x.dtype)


def low_pass_filter(x, cutoff=0.25):
    """
    x: [B, C, H, W]
    return: low-pass image, same shape
    """
    x_fft = _fftshift_2d(torch.fft.fft2(x, norm="ortho"))
    mask = gaussian_lowpass_mask(x, cutoff=cutoff)
    x_low = torch.fft.ifft2(_ifftshift_2d(x_fft * mask), norm="ortho").real
    return x_low


def log_fft_magnitude(x):
    """
    x: [B, C, H, W]
    """
    x_fft = _fftshift_2d(torch.fft.fft2(x, norm="ortho"))
    return torch.log1p(torch.abs(x_fft))


def bandpass_frequency_loss(pred, target, center=0.10, width=0.80, eps=1e-6):
    """
    约束 pred 和 target 在指定频带内的 Fourier magnitude 一致。
    用 log magnitude，避免高能量频点主导 loss。
    """
    pred_mag = log_fft_magnitude(pred)
    target_mag = log_fft_magnitude(target)

    mask = gaussian_bandpass_mask(pred, center=center, width=width)

    diff = torch.abs(pred_mag - target_mag) * mask
    denom = mask.sum().clamp_min(eps) * pred.shape[0] * pred.shape[1]
    return diff.sum() / denom