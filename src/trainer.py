"""Unified training loop and checkpoint management for all Assignment 2 models.

Supports all nine models:
- ``Clean`` (standard training, same 40-epoch schedule)
- ``AT-8``, ``AT-4`` (standard PGD-10 adversarial training, Eq. 1)
- ``Soft-4``, ``Soft-8`` (Part A soft labels from reference network)
- ``Label-r``, ``Label-c`` (Part B distortion-aware labels & constant control)
- ``Loss-r``, ``Loss-c`` (Part C distortion-aware loss & constant control)

Saves ``best.pt`` (highest validation PGD-10 accuracy, or clean accuracy for
``Clean``), ``final.pt`` (epoch 40), and ``history.json`` for every run.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.attacks import pgd_linf_attack
from src.config import EPS_4, EPS_8, STEP_1, STEP_2, TrainConfig, seed_everything
from src.data import get_train_val_test_loaders
from src.losses import (
    clean_training_step,
    part_a_soft_label_step,
    part_b_distortion_label_step,
    part_c_distortion_loss_step,
    standard_at_step,
)
from src.model import build_resnet18, load_checkpoint_model
from src.ssim import load_ssim_stats


@torch.no_grad()
def evaluate_clean_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    """Compute clean classification accuracy on a DataLoader.

    Args:
        model: Classifier accepting ``[0, 1]`` images.
        loader: Evaluation DataLoader.
        device: Target PyTorch device.
        use_amp: If True and on CUDA, run forward in FP16 autocast.

    Returns:
        Accuracy in ``[0, 1]``.
    """
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if amp_enabled:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def evaluate_pgd_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    eps: float = EPS_8,
    step_size: float = STEP_2,
    num_steps: int = 10,
    use_amp: bool = False,
) -> float:
    """Compute PGD-k robust accuracy (hard-label CE attack) on a DataLoader.

    Args:
        model: Classifier accepting ``[0, 1]`` images.
        loader: Evaluation DataLoader.
        device: Target PyTorch device.
        eps: L-infinity budget in ``[0, 1]`` pixel space.
        step_size: PGD step size in ``[0, 1]`` pixel space.
        num_steps: Number of PGD steps (10 for validation, 20 for test).
        use_amp: If True and on CUDA, use FP16 autocast (used for fast
            per-epoch validation; final test PGD-20 stays pure FP32).

    Returns:
        Robust accuracy in ``[0, 1]``.
    """
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if amp_enabled:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        x_adv = pgd_linf_attack(
            model,
            x,
            y,
            eps=eps,
            step_size=step_size,
            num_steps=num_steps,
            random_start=True,
            loss_type="ce",
            use_amp=amp_enabled,
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            preds = model(x_adv).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def _save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_metric: float,
    cfg: TrainConfig,
) -> None:
    """Persist model weights, optimizer state, and training metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_metric": val_metric,
            "model_name": cfg.model_name,
            "config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def train_model(cfg: TrainConfig, verbose: bool = True) -> Dict[str, object]:
    """Train one model end-to-end according to :class:`src.config.TrainConfig`.

    Saves outputs to ``<cfg.output_dir>/checkpoints/<cfg.model_name>/``:
      - ``best.pt``: Checkpoint with highest validation PGD-10 accuracy (or
        validation clean accuracy for ``Clean``).
      - ``final.pt``: Checkpoint after the final epoch (epoch 40).
      - ``history.json``: Per-epoch training/validation metrics and timing.

    Args:
        cfg: Fully populated :class:`src.config.TrainConfig`.
        verbose: If True, print concise per-epoch progress lines.

    Returns:
        Dictionary containing ``"model_name"``, ``"best_epoch"``,
        ``"best_val_metric"``, ``"best_checkpoint"``, ``"final_checkpoint"``,
        and ``"history"``.
    """
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Enforce canonical perturbation budgets for AT-4 vs 8/255 models.
    if cfg.model_name == "AT-4":
        cfg.eps = EPS_4
        cfg.step_size = STEP_1
    elif cfg.model_name != "Clean":
        cfg.eps = EPS_8
        cfg.step_size = STEP_2

    loaders = get_train_val_test_loaders(
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        val_size=cfg.val_size,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        download=True,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    model = build_resnet18(num_classes=10, normalize_input=True).to(device)
    if amp_enabled:
        model = model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(cfg.lr_milestones),
        gamma=cfg.lr_gamma,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # Load fixed reference network if required (Part A and Part B).
    ref_model: Optional[nn.Module] = None
    if cfg.model_name in {"Soft-4", "Soft-8", "Label-r", "Label-c"}:
        if not cfg.ref_checkpoint:
            raise ValueError(
                f"Model {cfg.model_name} requires cfg.ref_checkpoint to be set."
            )
        ref_model = load_checkpoint_model(cfg.ref_checkpoint, device=device, eval_mode=True)
        if amp_enabled:
            ref_model = ref_model.to(memory_format=torch.channels_last)

    # Load fixed SSIM calibration constants c and r_bar if required (Part B & C).
    c_val: Optional[float] = None
    constant_r: Optional[float] = None
    if cfg.model_name in {"Label-r", "Label-c", "Loss-r", "Loss-c"}:
        if not cfg.ssim_stats_path:
            raise ValueError(
                f"Model {cfg.model_name} requires cfg.ssim_stats_path to be set."
            )
        ssim_stats = load_ssim_stats(cfg.ssim_stats_path)
        c_val = float(ssim_stats["c"])
        if cfg.model_name in {"Label-c", "Loss-c"} or cfg.use_constant_r:
            constant_r = float(ssim_stats["r_bar"])

    save_name = cfg.run_name or cfg.model_name
    ckpt_dir = os.path.join(cfg.output_dir, "checkpoints", save_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best.pt")
    final_path = os.path.join(ckpt_dir, "final.pt")
    history_path = os.path.join(ckpt_dir, "history.json")

    history: List[Dict[str, float]] = []
    best_val_metric = -1.0
    best_epoch = 0
    total_start = time.time()

    if verbose:
        print(
            f"[{save_name}] Starting training ({cfg.model_name}) on {device} | "
            f"amp={amp_enabled}, epochs={cfg.epochs}, eps={cfg.eps*255:.1f}/255, "
            f"ref={cfg.ref_checkpoint}, c={c_val}, const_r={constant_r}, "
            f"part_b_mode={cfg.part_b_mode}"
        )

    for epoch in range(1, cfg.epochs + 1):
        ep_start = time.time()
        model.train()

        running_loss = 0.0
        running_train_acc = 0.0
        running_mean_r = 0.0
        n_batches = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            if amp_enabled:
                x = x.to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if cfg.model_name == "Clean":
                loss, step_info = clean_training_step(model, x, y, use_amp=amp_enabled)
                train_acc_val = step_info["train_acc"]
            elif cfg.model_name in {"AT-8", "AT-4"}:
                loss, step_info = standard_at_step(
                    model, x, y, eps=cfg.eps, step_size=cfg.step_size,
                    pgd_steps=cfg.pgd_steps, use_amp=amp_enabled
                )
                train_acc_val = step_info["train_pgd10_acc"]
            elif cfg.model_name in {"Soft-4", "Soft-8"}:
                assert ref_model is not None
                loss, step_info = part_a_soft_label_step(
                    model,
                    ref_model,
                    x,
                    y,
                    eps=cfg.eps,
                    step_size=cfg.step_size,
                    pgd_steps=cfg.pgd_steps,
                    lam=cfg.soft_lambda,
                    temperature=cfg.soft_temp,
                    use_amp=amp_enabled,
                )
                train_acc_val = step_info["train_pgd10_acc"]
            elif cfg.model_name in {"Label-r", "Label-c"}:
                assert ref_model is not None and c_val is not None
                loss, step_info = part_b_distortion_label_step(
                    model,
                    ref_model,
                    x,
                    y,
                    c=c_val,
                    eps=cfg.eps,
                    step_size=cfg.step_size,
                    pgd_steps=cfg.pgd_steps,
                    beta=cfg.label_beta,
                    part_b_mode=cfg.part_b_mode,
                    part_b_normalized=cfg.part_b_normalized,
                    inner_attack=cfg.part_b_inner_attack,
                    soft_lambda=cfg.soft_lambda,
                    constant_r=constant_r,
                    use_amp=amp_enabled,
                )
                train_acc_val = step_info["train_pgd10_acc"]
            elif cfg.model_name in {"Loss-r", "Loss-c"}:
                assert c_val is not None
                loss, step_info = part_c_distortion_loss_step(
                    model,
                    x,
                    y,
                    c=c_val,
                    eps=cfg.eps,
                    step_size=cfg.step_size,
                    pgd_steps=cfg.pgd_steps,
                    w_min=cfg.loss_w_min,
                    kl_lambda=cfg.loss_kl_lambda,
                    constant_r=constant_r,
                    use_amp=amp_enabled,
                )
                train_acc_val = step_info["train_pgd10_acc"]
            else:
                raise ValueError(f"Unknown model_name: {cfg.model_name!r}")

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += step_info["loss"]
            running_train_acc += train_acc_val
            running_mean_r += step_info.get("mean_r", 0.0)
            n_batches += 1

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # Validation evaluation on the 1,000 held-out images.
        val_clean_acc = evaluate_clean_accuracy(model, val_loader, device, use_amp=amp_enabled)
        if cfg.model_name == "Clean":
            val_pgd10_acc = 0.0
            selection_metric = val_clean_acc
        else:
            val_pgd10_acc = evaluate_pgd_accuracy(
                model,
                val_loader,
                device,
                eps=cfg.eps,
                step_size=cfg.step_size,
                num_steps=cfg.pgd_steps,
                use_amp=amp_enabled,
            )
            selection_metric = val_pgd10_acc

        ep_time = time.time() - ep_start
        record: Dict[str, float] = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": running_loss / max(n_batches, 1),
            "train_pgd10_acc": running_train_acc / max(n_batches, 1),
            "val_clean_acc": val_clean_acc,
            "val_pgd10_acc": val_pgd10_acc,
            "mean_r": running_mean_r / max(n_batches, 1),
            "epoch_seconds": ep_time,
        }
        history.append(record)

        if selection_metric > best_val_metric:
            best_val_metric = selection_metric
            best_epoch = epoch
            _save_checkpoint(best_path, model, optimizer, epoch, best_val_metric, cfg)

        if verbose:
            metric_label = "val_clean" if cfg.model_name == "Clean" else "val_pgd10"
            print(
                f"[{save_name}] Ep {epoch:02d}/{cfg.epochs} | lr={current_lr:.4f} | "
                f"loss={record['train_loss']:.4f} | train_acc={record['train_pgd10_acc']*100:.2f}% | "
                f"val_clean={val_clean_acc*100:.2f}% | {metric_label}={selection_metric*100:.2f}% | "
                f"best={best_val_metric*100:.2f}% (ep {best_epoch}) | {ep_time:.1f}s"
            )

    _save_checkpoint(final_path, model, optimizer, cfg.epochs, selection_metric, cfg)

    summary = {
        "model_name": save_name,
        "base_model_name": cfg.model_name,
        "best_epoch": best_epoch,
        "best_val_metric": best_val_metric,
        "total_seconds": time.time() - total_start,
        "config": asdict(cfg),
        "history": history,
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "model_name": save_name,
        "best_epoch": best_epoch,
        "best_val_metric": best_val_metric,
        "best_checkpoint": best_path,
        "final_checkpoint": final_path,
        "history_path": history_path,
    }
