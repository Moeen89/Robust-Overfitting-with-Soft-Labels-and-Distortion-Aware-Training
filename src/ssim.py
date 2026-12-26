"""SSIM distortion measure ``r(x, x')`` and fixed calibration statistics.

Implements the Structural Similarity Index (Wang et al., 2004) in pure PyTorch
for fast GPU execution, together with the normalized distortion measure of
Eq. (2) in Graded Assignment 2:

.. math::
    r(x, x') = \\min\\!\\left(1,\\; \\frac{1 - \\mathrm{SSIM}(x, x')}{c}\\right) \\in [0, 1]

where ``c`` is computed once as the 95th percentile of ``1 - SSIM(x, x')`` over
PGD-10 adversarial samples of 5,000 training images crafted against ``AT-8``,
and ``r_bar`` is the mean of ``r(x, x')`` over those same 5,000 samples.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.attacks import pgd_linf_attack
from src.config import EPS_8, STEP_2


@lru_cache(maxsize=8)
def _gaussian_window_2d(
    window_size: int, sigma: float, channels: int, device_str: str, dtype_str: str
) -> torch.Tensor:
    """Create and cache a separable 2D Gaussian convolution kernel for SSIM.

    Args:
        window_size: Odd spatial kernel width (11 in Wang et al., 2004).
        sigma: Standard deviation of the Gaussian window (1.5 in Wang et al.).
        channels: Number of color channels (3 for RGB CIFAR-10).
        device_str: String representation of target device for cache keying.
        dtype_str: String representation of tensor dtype for cache keying.

    Returns:
        Depthwise convolution weight tensor of shape ``(channels, 1, K, K)``.
    """
    dtype = getattr(torch, dtype_str.replace("torch.", ""))
    device = torch.device(device_str)
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    gauss_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    window_2d = torch.outer(gauss_1d, gauss_1d)
    return window_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


@torch.no_grad()
def ssim_batch(
    x: torch.Tensor,
    x_adv: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample SSIM averaged over pixels and color channels.

    Uses reflect padding with an 11x11 Gaussian window (``sigma=1.5``) and
    stability constants ``C1 = (0.01 * L)^2``, ``C2 = (0.03 * L)^2`` (Wang et
    al., 2004), where ``L = data_range = 1.0`` for ``[0, 1]`` images.

    Args:
        x: Clean images of shape ``(B, C, H, W)`` in ``[0, 1]``.
        x_adv: Adversarial images of shape ``(B, C, H, W)`` in ``[0, 1]``.
        window_size: Gaussian window size (default 11).
        sigma: Gaussian standard deviation (default 1.5).
        data_range: Dynamic range ``L`` of pixel values (default 1.0).

    Returns:
        1D tensor of shape ``(B,)`` containing ``SSIM(x_i, x'_i)`` for each
        sample in the batch.
    """
    x_f = x.detach().float()
    y_f = x_adv.detach().float()
    channels = x_f.shape[1]
    pad = window_size // 2

    window = _gaussian_window_2d(
        window_size, sigma, channels, str(x_f.device), str(x_f.dtype)
    )

    x_pad = F.pad(x_f, (pad, pad, pad, pad), mode="reflect")
    y_pad = F.pad(y_f, (pad, pad, pad, pad), mode="reflect")

    mu_x = F.conv2d(x_pad, window, groups=channels)
    mu_y = F.conv2d(y_pad, window, groups=channels)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x_pad * x_pad, window, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(y_pad * y_pad, window, groups=channels) - mu_y2
    sigma_xy = F.conv2d(x_pad * y_pad, window, groups=channels) - mu_xy

    # Clamp small negative floating-point variance artifacts to zero.
    sigma_x2 = torch.clamp(sigma_x2, min=0.0)
    sigma_y2 = torch.clamp(sigma_y2, min=0.0)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = numerator / denominator

    # Average over channels and spatial pixels -> shape (B,).
    return ssim_map.mean(dim=(1, 2, 3))


@torch.no_grad()
def compute_distortion_r(
    x: torch.Tensor,
    x_adv: torch.Tensor,
    c: float,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized distortion ``r(x, x')`` from Eq. (2) without gradients.

    .. math::
        d(x, x') = 1 - \\mathrm{SSIM}(x, x'), \\qquad
        r(x, x') = \\mathrm{clip}\\!\\left(\\frac{d(x, x')}{c},\\; 0,\\; 1\\right)

    Args:
        x: Clean images of shape ``(B, C, H, W)`` in ``[0, 1]``.
        x_adv: Adversarial images of shape ``(B, C, H, W)`` in ``[0, 1]``.
        c: Positive normalization constant (95th percentile of ``1 - SSIM``).
        window_size: SSIM Gaussian window size.
        sigma: SSIM Gaussian standard deviation.

    Returns:
        A tuple ``(r, one_minus_ssim)``, each a detached 1D tensor of shape ``(B,)``.
    """
    if c <= 0.0:
        raise ValueError(f"Calibration constant c must be positive, got {c}.")
    ssim_vals = ssim_batch(x, x_adv, window_size=window_size, sigma=sigma)
    one_minus_ssim = torch.clamp(1.0 - ssim_vals, min=0.0)
    r = torch.clamp(one_minus_ssim / c, min=0.0, max=1.0)
    return r, one_minus_ssim


def calibrate_ssim_stats(
    at8_model: nn.Module,
    probe_loader: DataLoader,
    output_dir: str,
    eps: float = EPS_8,
    step_size: float = STEP_2,
    num_steps: int = 10,
    device: torch.device | str = "cuda:0",
) -> Dict[str, float]:
    """Compute and persist ``c`` (95th percentile) and ``r_bar`` (mean of ``r``).

    Crafts PGD-10 adversarial samples against ``AT-8`` on the deterministic
    5,000-image training probe set, computes ``1 - SSIM(x, x')`` for every image,
    sets ``c`` to the 95th percentile, computes ``r`` and its mean ``r_bar``,
    and saves:
      - ``<output_dir>/ssim_stats.json``: scalar summary (``c``, ``r_bar``, etc.)
      - ``<output_dir>/ssim_probe_samples.npz``: full ``one_minus_ssim`` and ``r``
        arrays plus the 3 smallest and 3 largest ``1 - SSIM`` clean/adversarial
        image pairs and labels for Part B Task 2 visualization.

    Args:
        at8_model: Trained ``AT-8`` model in ``eval()`` mode.
        probe_loader: Deterministic DataLoader over 5,000 training images.
        output_dir: Directory where JSON and NPZ artifacts will be saved.
        eps: L-infinity budget (``8/255``).
        step_size: PGD step size (``2/255``).
        num_steps: PGD iterations (10).
        device: Execution device.

    Returns:
        Dictionary of summary statistics including ``"c"`` and ``"r_bar"``.
    """
    os.makedirs(output_dir, exist_ok=True)
    device_obj = torch.device(device)
    at8_model.to(device_obj)
    at8_model.eval()

    all_clean = []
    all_adv = []
    all_labels = []
    all_d = []

    for x, y in probe_loader:
        x = x.to(device_obj)
        y = y.to(device_obj)
        x_adv = pgd_linf_attack(
            at8_model,
            x,
            y,
            eps=eps,
            step_size=step_size,
            num_steps=num_steps,
            random_start=True,
            loss_type="ce",
        )
        ssim_vals = ssim_batch(x, x_adv)
        d_vals = torch.clamp(1.0 - ssim_vals, min=0.0)

        all_clean.append(x.cpu().numpy())
        all_adv.append(x_adv.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        all_d.append(d_vals.cpu().numpy())

    clean_arr = np.concatenate(all_clean, axis=0)
    adv_arr = np.concatenate(all_adv, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    d_arr = np.concatenate(all_d, axis=0)

    c_val = float(np.percentile(d_arr, 95))
    r_arr = np.clip(d_arr / c_val, 0.0, 1.0)
    r_bar = float(np.mean(r_arr))

    # Identify exact indices of the 3 smallest and 3 largest (1 - SSIM) samples.
    sorted_idx = np.argsort(d_arr)
    smallest_idx = sorted_idx[:3]
    largest_idx = sorted_idx[-3:][::-1]

    stats: Dict[str, float] = {
        "num_samples": int(len(d_arr)),
        "c": c_val,
        "r_bar": r_bar,
        "one_minus_ssim_min": float(np.min(d_arr)),
        "one_minus_ssim_median": float(np.median(d_arr)),
        "one_minus_ssim_mean": float(np.mean(d_arr)),
        "one_minus_ssim_max": float(np.max(d_arr)),
        "r_median": float(np.median(r_arr)),
        "r_frac_clipped_at_1": float(np.mean(r_arr >= 1.0 - 1e-8)),
    }

    stats_path = os.path.join(output_dir, "ssim_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    npz_path = os.path.join(output_dir, "ssim_probe_samples.npz")
    np.savez_compressed(
        npz_path,
        one_minus_ssim=d_arr,
        r=r_arr,
        c=np.array(c_val, dtype=np.float64),
        r_bar=np.array(r_bar, dtype=np.float64),
        smallest_clean=clean_arr[smallest_idx],
        smallest_adv=adv_arr[smallest_idx],
        smallest_labels=labels_arr[smallest_idx],
        smallest_d=d_arr[smallest_idx],
        smallest_r=r_arr[smallest_idx],
        largest_clean=clean_arr[largest_idx],
        largest_adv=adv_arr[largest_idx],
        largest_labels=labels_arr[largest_idx],
        largest_d=d_arr[largest_idx],
        largest_r=r_arr[largest_idx],
    )
    return stats


def load_ssim_stats(stats_path: str) -> Dict[str, float]:
    """Load previously calibrated ``c`` and ``r_bar`` from ``ssim_stats.json``.

    Args:
        stats_path: Path to the JSON file written by :func:`calibrate_ssim_stats`.

    Returns:
        Dictionary containing ``"c"`` and ``"r_bar"``.
    """
    with open(stats_path, "r", encoding="utf-8") as f:
        return json.load(f)
