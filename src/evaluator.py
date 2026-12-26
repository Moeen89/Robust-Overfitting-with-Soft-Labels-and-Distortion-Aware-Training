"""Comprehensive evaluation utilities for Parts A, B, and C.

Implements all metrics required by Graded Assignment 2:
1. Full CIFAR-10 test set (10,000 images):
   - Clean accuracy (best and final checkpoints)
   - PGD-20 robust accuracy at ``eps=8/255, step_size=2/255`` (best and final)
   - Robust overfitting gap: ``PGD-20(best) - PGD-20(final)``
2. First 1,000 CIFAR-10 test images (final checkpoint):
   - AutoAttack (standard L-infinity, ``eps=8/255``) robust accuracy
   - PGD-20 robust accuracy on the exact same 1,000 images for direct comparison
3. Part A Task 3 Reference Probe:
   - Crafts PGD-10 samples ``x'`` against ``Soft-4`` on 5,000 training images,
     and evaluates ``Clean`` (``eps_ref=0``), ``AT-4``, and ``AT-8`` on the
     exact same ``x`` and ``x'``, reporting accuracy and mean true-class
     probability for each reference.
"""

from __future__ import annotations

import json
import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.attacks import pgd_linf_attack, run_autoattack
from src.config import EPS_8, STEP_2
from src.data import (
    get_first_k_test_loader,
    get_train_probe_loader,
    get_train_val_test_loaders,
)
from src.model import load_checkpoint_model
from src.trainer import evaluate_clean_accuracy, evaluate_pgd_accuracy


def _collect_loader_tensors(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate all batches from a small DataLoader into CPU tensors."""
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def evaluate_model_metrics(
    model_name: str,
    best_ckpt: str,
    final_ckpt: str,
    output_dir: str = "./outputs",
    data_dir: str = "./data",
    device: str = "cuda:0",
    batch_size: int = 256,
    aa_batch_size: int = 128,
    num_workers: int = 2,
    skip_autoattack: bool = False,
) -> Dict[str, float | str | None]:
    """Evaluate best and final checkpoints of a model on all required metrics.

    Results are saved to ``<output_dir>/metrics/<model_name>.json``.

    Args:
        model_name: Canonical model name (e.g., ``"AT-8"``).
        best_ckpt: Path to ``best.pt`` checkpoint.
        final_ckpt: Path to ``final.pt`` checkpoint.
        output_dir: Root output directory.
        data_dir: CIFAR-10 data directory.
        device: Execution device string (e.g., ``"cuda:0"``).
        batch_size: Evaluation batch size for full test set clean & PGD-20.
        aa_batch_size: Batch size for AutoAttack on first 1,000 test images.
        num_workers: Number of DataLoader workers.
        skip_autoattack: If True, skips AutoAttack (useful for fast smoke tests).

    Returns:
        Dictionary of all scalar metrics (accuracies in ``[0, 1]``).
    """
    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")
    loaders = get_train_val_test_loaders(
        data_dir=data_dir,
        eval_batch_size=batch_size,
        num_workers=num_workers,
        download=True,
    )
    test_loader = loaders["test"]
    first_1k_loader = get_first_k_test_loader(
        data_dir=data_dir, k=1000, batch_size=batch_size, num_workers=num_workers, download=False
    )

    print(f"[Eval {model_name}] Evaluating BEST checkpoint: {best_ckpt}")
    best_model = load_checkpoint_model(best_ckpt, device=device_obj, eval_mode=True)
    best_clean = evaluate_clean_accuracy(best_model, test_loader, device_obj)
    best_pgd20 = evaluate_pgd_accuracy(
        best_model, test_loader, device_obj, eps=EPS_8, step_size=STEP_2, num_steps=20
    )
    del best_model

    print(f"[Eval {model_name}] Evaluating FINAL checkpoint: {final_ckpt}")
    final_model = load_checkpoint_model(final_ckpt, device=device_obj, eval_mode=True)
    final_clean = evaluate_clean_accuracy(final_model, test_loader, device_obj)
    final_pgd20 = evaluate_pgd_accuracy(
        final_model, test_loader, device_obj, eps=EPS_8, step_size=STEP_2, num_steps=20
    )

    # First 1,000 test images: PGD-20 and AutoAttack on FINAL checkpoint.
    final_pgd20_1k = evaluate_pgd_accuracy(
        final_model, first_1k_loader, device_obj, eps=EPS_8, step_size=STEP_2, num_steps=20
    )

    final_aa_1k: float | None = None
    if not skip_autoattack:
        print(f"[Eval {model_name}] Running AutoAttack on first 1,000 test images...")
        x_1k, y_1k = _collect_loader_tensors(first_1k_loader)
        final_aa_1k, _ = run_autoattack(
            final_model,
            x_1k,
            y_1k,
            eps=EPS_8,
            batch_size=aa_batch_size,
            version="standard",
            device=device_obj,
            verbose=False,
        )

    gap = best_pgd20 - final_pgd20

    # Extract best_epoch from history if available.
    best_epoch = None
    hist_path = os.path.join(os.path.dirname(best_ckpt), "history.json")
    if os.path.exists(hist_path):
        with open(hist_path, "r", encoding="utf-8") as f:
            best_epoch = json.load(f).get("best_epoch")

    metrics: Dict[str, float | str | None] = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_clean_acc": best_clean,
        "best_pgd20_acc": best_pgd20,
        "final_clean_acc": final_clean,
        "final_pgd20_acc": final_pgd20,
        "overfitting_gap": gap,
        "final_pgd20_1k_acc": final_pgd20_1k,
        "final_autoattack_1k_acc": final_aa_1k,
    }

    metrics_dir = os.path.join(output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    out_path = os.path.join(metrics_dir, f"{model_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    aa_str = f"{final_aa_1k*100:.2f}%" if final_aa_1k is not None else "SKIPPED"
    print(
        f"[Eval {model_name}] DONE | Best: clean={best_clean*100:.2f}%, PGD20={best_pgd20*100:.2f}% | "
        f"Final: clean={final_clean*100:.2f}%, PGD20={final_pgd20*100:.2f}% | "
        f"Gap={gap*100:+.2f}% | 1k PGD20={final_pgd20_1k*100:.2f}%, AA={aa_str}"
    )
    return metrics


def evaluate_part_a_references(
    soft4_ckpt: str,
    clean_ckpt: str,
    at4_ckpt: str,
    at8_ckpt: str,
    output_dir: str = "./outputs",
    data_dir: str = "./data",
    num_samples: int = 5000,
    batch_size: int = 128,
    seed: int = 42,
    device: str = "cuda:0",
    num_workers: int = 2,
) -> Dict[str, Dict[str, float]]:
    """Run the Part A Task 3 reference diagnostic on 5,000 training images.

    Crafts PGD-10 adversarial samples ``x'`` (``eps=8/255, step_size=2/255``)
    against ``Soft-4`` for 5,000 unaugmented training images, and evaluates
    three reference models on the exact same clean ``x`` and adversarial ``x'``:
      - ``Clean`` (``eps_ref = 0``, final checkpoint)
      - ``AT-4`` (``eps_ref = 4/255``, best checkpoint)
      - ``AT-8`` (``eps_ref = 8/255``, best checkpoint)

    For each reference, computes both classification accuracy and mean
    predicted probability assigned to the true class ``p_ref(·)_y``.

    Args:
        soft4_ckpt: Path to trained ``Soft-4`` checkpoint.
        clean_ckpt: Path to trained ``Clean`` final checkpoint.
        at4_ckpt: Path to trained ``AT-4`` checkpoint.
        at8_ckpt: Path to trained ``AT-8`` checkpoint.
        output_dir: Root output directory.
        data_dir: CIFAR-10 data directory.
        num_samples: Number of training images to probe (default 5,000).
        batch_size: Batch size for PGD-10 crafting and inference.
        seed: Dataset split seed matching training.
        device: Target PyTorch device.
        num_workers: DataLoader worker count.

    Returns:
        Nested dictionary keyed by reference name (``"Clean (eps_ref=0)"``,
        ``"AT-4 (eps_ref=4/255)"``, ``"AT-8 (eps_ref=8/255)"``) containing
        ``clean_acc``, ``clean_true_prob``, ``adv_acc``, and ``adv_true_prob``.
    """
    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")
    probe_loader = get_train_probe_loader(
        data_dir=data_dir,
        num_samples=num_samples,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        download=True,
    )

    soft4_model = load_checkpoint_model(soft4_ckpt, device=device_obj, eval_mode=True)
    ref_models: Dict[str, nn.Module] = {
        "Clean (eps_ref=0)": load_checkpoint_model(clean_ckpt, device=device_obj, eval_mode=True),
        "AT-4 (eps_ref=4/255)": load_checkpoint_model(at4_ckpt, device=device_obj, eval_mode=True),
        "AT-8 (eps_ref=8/255)": load_checkpoint_model(at8_ckpt, device=device_obj, eval_mode=True),
    }

    accum = {
        name: {"clean_correct": 0, "clean_prob_sum": 0.0, "adv_correct": 0, "adv_prob_sum": 0.0}
        for name in ref_models
    }
    total = 0

    for x, y in probe_loader:
        x = x.to(device_obj, non_blocking=True)
        y = y.to(device_obj, non_blocking=True)
        x_adv = pgd_linf_attack(
            soft4_model,
            x,
            y,
            eps=EPS_8,
            step_size=STEP_2,
            num_steps=10,
            random_start=True,
            loss_type="ce",
        )
        batch_idx = torch.arange(y.size(0), device=device_obj)
        with torch.no_grad():
            for name, ref in ref_models.items():
                p_clean = F.softmax(ref(x), dim=1)
                p_adv = F.softmax(ref(x_adv), dim=1)

                accum[name]["clean_correct"] += (p_clean.argmax(dim=1) == y).sum().item()
                accum[name]["clean_prob_sum"] += p_clean[batch_idx, y].sum().item()
                accum[name]["adv_correct"] += (p_adv.argmax(dim=1) == y).sum().item()
                accum[name]["adv_prob_sum"] += p_adv[batch_idx, y].sum().item()
        total += y.size(0)

    results: Dict[str, Dict[str, float]] = {}
    for name, st in accum.items():
        results[name] = {
            "num_samples": float(total),
            "clean_acc": st["clean_correct"] / total,
            "clean_true_prob": st["clean_prob_sum"] / total,
            "adv_acc": st["adv_correct"] / total,
            "adv_true_prob": st["adv_prob_sum"] / total,
        }

    metrics_dir = os.path.join(output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    out_path = os.path.join(metrics_dir, "part_a_reference_probe.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[Part A Ref Probe] Saved results to {out_path}")
    for name, res in results.items():
        print(
            f"  {name:22s} | x: acc={res['clean_acc']*100:.2f}%, mean p(y)={res['clean_true_prob']:.4f} | "
            f"x': acc={res['adv_acc']*100:.2f}%, mean p(y)={res['adv_true_prob']:.4f}"
        )
    return results
