"""Uncalibrated quantile regression for continuous CT intensities.

Inspired by the quantile predictor used in semCRC (MICCAI 2025), not its
semantic partitioning or conformal calibration procedure.
"""
import math

import torch
import torch.nn.functional as F


def is_interval_mode(opt):
    return getattr(opt, 'uncertainty_method', 'legacy') in ('quantile', 'qutcc_fullq')


def validate_levels(lower, upper):
    if not (math.isfinite(lower) and math.isfinite(upper)
            and 0 < lower < 0.5 < upper < 1):
        raise ValueError('Quantiles must satisfy 0 < lower < 0.5 < upper < 1')


def ordered_quantiles(lower, gap_logits, min_width=1e-6):
    if lower.shape != gap_logits.shape:
        raise ValueError('Quantile head shapes must match')
    if not math.isfinite(min_width) or min_width <= 0:
        raise ValueError('min_width must be finite and positive')
    upper = lower + F.softplus(gap_logits) + min_width
    return lower, upper


def pinball_loss(prediction, target, level):
    if not 0 < level < 1:
        raise ValueError('Quantile level must be in (0, 1)')
    if prediction.shape != target.shape:
        raise ValueError('Quantile prediction and target shapes must match')
    residual = target - prediction
    return torch.maximum(level * residual, (level - 1.0) * residual).mean()


def quantile_loss(lower, upper, target, levels=(0.1, 0.9)):
    validate_levels(*levels)
    return pinball_loss(lower, target, levels[0]) + pinball_loss(upper, target, levels[1])


def width_to_control(width, scale=0.02):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Quantile control scale must be finite and positive')
    # Reconstruction losses must not teach interval heads to game the gates.
    return torch.log1p(width.detach().clamp_min(0) / scale)


def model_config(opt):
    mode = getattr(opt, 'fnet_mode', 'plain')
    if mode != 'off' and getattr(opt, 'use_lowpass_fnet', False):
        mode = 'lowpass'
    defaults = {
        'quantile_lower': 0.1, 'quantile_upper': 0.9,
        'quantile_control_scale': 0.02, 'lowpass_cutoff': 0.25,
        'uncertainty_hf_cutoff': 0.25, 'context_bank_size': 128,
        'use_uncertainty_context': False, 'use_uncertainty_warp_gate': False,
        'unet_dim': 128, 'dataset_shape': 512,
    }
    config = {key: getattr(opt, key, default) for key, default in defaults.items()}
    method = getattr(opt, 'uncertainty_method', 'quantile')
    config.update(uncertainty_method=method, fnet_mode=mode)
    if method == 'qutcc_fullq':
        config.update(fullq_version=1, quantile_conditioning='all_residual_blocks_centered',
                      fullq_epsilon=getattr(opt, 'fullq_epsilon', 1e-4))
    return config
