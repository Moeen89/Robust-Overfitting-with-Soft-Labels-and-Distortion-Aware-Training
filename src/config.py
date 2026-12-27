"""Configuration constants, default hyperparameters, and reproducibility helpers.

All models in Graded Assignment 2 share the same dataset split, CIFAR-style
ResNet-18 architecture, optimization schedule, and pixel-space threat model so
that comparisons across Parts A, B, and C are strictly controlled.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


# CIFAR-10 channel statistics applied *inside* the model forward pass so that
# all adversarial perturbations, SSIM computations, and AutoAttack evaluations
# operate strictly in the [0, 1] pixel space.
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2471, 0.2435, 0.2616)

# Standard threat model budgets in [0, 1] pixel space.
EPS_8: float = 8.0 / 255.0
STEP_2: float = 2.0 / 255.0
EPS_4: float = 4.0 / 255.0
STEP_1: float = 1.0 / 255.0

# Canonical model identifiers matching Table 1 of Graded Assignment 2.
TABLE1_MODELS: Tuple[str, ...] = (
    "AT-8",
    "AT-4",
    "Soft-4",
    "Soft-8",
    "Label-r",
    "Label-c",
    "Loss-r",
    "Loss-c",
)

ALL_MODELS: Tuple[str, ...] = ("Clean",) + TABLE1_MODELS


@dataclass
class TrainConfig:
    """Shared training hyperparameters for all models in Assignment 2.

    Attributes:
        model_name: Canonical model name (e.g., ``"AT-8"``, ``"Soft-4"``).
        data_dir: Root directory where CIFAR-10 is downloaded/cached.
        output_dir: Root output directory for checkpoints, logs, and results.
        seed: Master random seed for data split and model initialization.
        val_size: Number of CIFAR-10 training images held out for validation.
        epochs: Total training epochs (common setup: 40).
        batch_size: Mini-batch size for SGD (common setup: 128).
        lr: Initial SGD learning rate (common setup: 0.1).
        momentum: SGD momentum factor (common setup: 0.9).
        weight_decay: L2 weight decay coefficient (common setup: 5e-4).
        lr_milestones: Epochs after which learning rate is decayed by 0.1.
        lr_gamma: Multiplicative factor for learning rate decay.
        eps: L-infinity perturbation budget in [0, 1] pixel space.
        step_size: PGD per-step size in [0, 1] pixel space.
        pgd_steps: Number of PGD steps during training and validation.
        num_workers: Number of DataLoader worker processes.
        device: PyTorch device string (e.g., ``"cuda:0"``, ``"cpu"``).
        soft_lambda: Weight on reference prediction in Part A soft labels.
        soft_temp: Softmax temperature for reference logits in Part A.
        label_beta: TRADES robustness-to-clean ratio ``beta`` in Part B
            (default 6.0 -> ``1/7`` clean CE + ``6/7`` robust KL).
        part_b_mode: Part B soft-label formulation (``"anchored"``,
            ``"two_way"``, ``"three_way"``, or ``"derivative_gated"``).
        part_b_normalized: If True, normalize TRADES weights to sum to 1
            (``1/(1+beta)`` and ``beta/(1+beta)``) so gradient scale matches AT-8.
        part_b_inner_attack: Inner PGD-10 loss for Part B (``"ce"`` or ``"kl"``).
        loss_w_min: Minimum adversarial BCE weight floor in Part C (default 0.5).
        loss_kl_lambda: Weight on distortion-gated MART inconsistency in Part C (default 8.0).
        ref_checkpoint: Optional path to a fixed reference network checkpoint.
        ssim_stats_path: Optional path to JSON containing fixed ``c`` and ``r_bar``.
        use_constant_r: If True, use constant ``r_bar`` (control models).
        use_amp: If True, use FP16 mixed precision + ``channels_last`` on CUDA
            (4-5x faster on NVIDIA T4 Tensor Cores with FP32 losses/PGD updates).
        run_name: Optional checkpoint/output folder override (defaults to ``model_name``).
    """

    model_name: str = "AT-8"
    data_dir: str = "./data"
    output_dir: str = "./outputs"
    seed: int = 42
    val_size: int = 1000
    epochs: int = 40
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_milestones: Tuple[int, ...] = (20, 30)
    lr_gamma: float = 0.1
    eps: float = EPS_8
    step_size: float = STEP_2
    pgd_steps: int = 10
    num_workers: int = 2
    device: str = "cuda:0"
    soft_lambda: float = 0.6
    soft_temp: float = 1.0
    label_beta: float = 6.0
    part_b_mode: str = "anchored"
    part_b_normalized: bool = True
    part_b_inner_attack: str = "ce"
    loss_w_min: float = 0.5
    loss_kl_lambda: float = 8.0
    ref_checkpoint: str | None = None
    ssim_stats_path: str | None = None
    use_constant_r: bool = False
    use_amp: bool = True
    run_name: str | None = None


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments.

    Args:
        seed: Integer random seed.
        deterministic: If True, enforces deterministic cuDNN kernels (slightly
            slower). When False, enables ``cudnn.benchmark`` for faster GPU
            training on fixed 32x32 CIFAR-10 inputs.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
