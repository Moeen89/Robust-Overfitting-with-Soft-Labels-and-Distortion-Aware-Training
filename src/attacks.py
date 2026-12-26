"""Adversarial attack routines operating strictly in [0, 1] pixel space.

Implements L-infinity Projected Gradient Descent (Madry et al., 2018) with both
hard-label cross-entropy (standard AT, Part A, Part C, and evaluation) and
KL-divergence (TRADES-style inner maximization for Part B) objectives, as well
as an AutoAttack (Croce and Hein, 2020) evaluation helper.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EPS_8, STEP_2


def pgd_linf_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = EPS_8,
    step_size: float = STEP_2,
    num_steps: int = 10,
    random_start: bool = True,
    loss_type: Literal["ce", "kl"] = "ce",
    use_amp: bool = False,
) -> torch.Tensor:
    """Craft L-infinity PGD adversarial examples in ``[0, 1]`` pixel space.

    The model is temporarily switched to ``eval()`` mode and parameter gradients
    are disabled during inner maximization so that:
      1. Adversarial crafting does not corrupt BatchNorm running statistics.
      2. Autograd skips computing parameter gradients ``dL/dW`` across all PGD
         steps (only ``dL/dx`` is needed), yielding a substantial speedup.
    When ``use_amp=True`` on CUDA, forward/backward convolutions use FP16 Tensor
    Cores while ``x_adv`` updates, logits loss evaluation, and ``grad.sign()``
    remain in FP32 with static loss scaling (1024x) to prevent FP16 underflow.

    Inner maximization objectives:
        - ``loss_type="ce"`` (Madry et al., 2018):
          ``argmax_{||x' - x||_inf <= eps, x' in [0,1]} L_CE(f_theta(x'), y)``
        - ``loss_type="kl"`` (TRADES, Zhang et al., 2019):
          ``argmax_{||x' - x||_inf <= eps, x' in [0,1]} D_KL(p_theta(x) || p_theta(x'))``

    Args:
        model: Target classifier accepting ``[0, 1]`` inputs and returning logits.
        x: Clean input batch of shape ``(B, C, H, W)`` in ``[0, 1]``.
        y: Ground-truth integer class labels of shape ``(B,)``.
        eps: L-infinity perturbation radius in ``[0, 1]`` pixel space.
        step_size: Step size per PGD iteration in ``[0, 1]`` pixel space.
        num_steps: Number of PGD iterations (10 for training/val, 20 for test).
        random_start: If True, initialize uniformly inside the L-infinity ball
            ``[-eps, eps]`` clipped to ``[0, 1]``.
        loss_type: Inner maximization loss (``"ce"`` or ``"kl"``).
        use_amp: If True and on CUDA, run forward/backward under FP16 autocast.

    Returns:
        Detached FP32 adversarial batch ``x_adv`` of shape ``(B, C, H, W)``
        satisfying ``0 <= x_adv <= 1`` and ``||x_adv - x||_inf <= eps``.
    """
    was_training = model.training
    model.eval()
    amp_enabled = bool(use_amp and x.is_cuda)

    # Temporarily freeze parameter requires_grad so backward skips dL/dW GEMMs.
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        x_orig = x.detach()
        if random_start:
            delta = torch.empty_like(x_orig).uniform_(-eps, eps)
            x_adv = torch.clamp(x_orig + delta, 0.0, 1.0).detach()
        else:
            x_adv = x_orig.clone().detach()

        # Precompute detached clean probabilities once if using TRADES KL inner max.
        p_clean = None
        if loss_type == "kl":
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                p_clean = F.softmax(model(x_orig).float(), dim=1).detach()

        for _ in range(num_steps):
            x_adv.requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(x_adv)
            logits_f = logits.float()
            if loss_type == "ce":
                loss = F.cross_entropy(logits_f, y, reduction="mean")
            elif loss_type == "kl":
                assert p_clean is not None
                log_p_adv = F.log_softmax(logits_f, dim=1)
                loss = F.kl_div(log_p_adv, p_clean, reduction="batchmean")
            else:
                raise ValueError(f"Unsupported loss_type: {loss_type!r}")

            # Static scale keeps FP16 intermediate backward gradients out of underflow;
            # sign(1024 * g) == sign(g) exactly.
            scaled_loss = loss * 1024.0 if amp_enabled else loss
            (grad,) = torch.autograd.grad(scaled_loss, x_adv, only_inputs=True)
            with torch.no_grad():
                x_adv = x_adv + step_size * grad.sign()
                x_adv = torch.max(torch.min(x_adv, x_orig + eps), x_orig - eps)
                x_adv = torch.clamp(x_adv, 0.0, 1.0).detach()
    finally:
        for p, req in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(req)
        if was_training:
            model.train()

    return x_adv


def run_autoattack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = EPS_8,
    batch_size: int = 128,
    version: str = "standard",
    device: torch.device | str = "cuda:0",
    verbose: bool = False,
) -> tuple[float, torch.Tensor]:
    """Evaluate robust accuracy under standard L-infinity AutoAttack.

    Uses the official ``autoattack`` package (Croce and Hein, 2020) running the
    parameter-free ensemble ``APGD-CE``, ``APGD-DLR``, ``FAB``, and ``Square``.
    Because :class:`src.model.CIFARResNet18` applies CIFAR-10 normalization
    internally, AutoAttack operates directly on ``[0, 1]`` pixel-space inputs.

    Args:
        model: Target model in ``eval()`` mode accepting ``[0, 1]`` images.
        x: Clean images tensor of shape ``(N, 3, 32, 32)`` in ``[0, 1]``.
        y: Ground-truth integer labels of shape ``(N,)``.
        eps: L-infinity perturbation budget (default ``8/255``).
        batch_size: Mini-batch size passed to AutoAttack.
        version: AutoAttack suite version (``"standard"``).
        device: Execution device.
        verbose: Whether to print AutoAttack progress logs.

    Returns:
        A tuple ``(robust_accuracy, x_adv)`` where ``robust_accuracy`` is in
        ``[0, 1]`` and ``x_adv`` contains the crafted adversarial images on CPU.

    Raises:
        ImportError: If the ``autoattack`` package is not installed.
    """
    try:
        from autoattack import AutoAttack
    except ImportError as exc:
        raise ImportError(
            "autoattack is required for AutoAttack evaluation. Install it via:\n"
            "  pip install git+https://github.com/fra31/auto-attack.git"
        ) from exc

    model.eval()
    device_obj = torch.device(device)
    adversary = AutoAttack(
        model,
        norm="Linf",
        eps=eps,
        version=version,
        device=device_obj,
        verbose=verbose,
    )
    x_adv = adversary.run_standard_evaluation(x.to(device_obj), y.to(device_obj), bs=batch_size)

    correct = 0
    total = y.size(0)
    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            logits = model(x_adv[start:end].to(device_obj))
            preds = logits.argmax(dim=1).cpu()
            correct += (preds == y[start:end].cpu()).sum().item()

    robust_acc = correct / total
    return robust_acc, x_adv.cpu()
