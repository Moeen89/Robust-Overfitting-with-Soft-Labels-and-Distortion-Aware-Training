"""Fast unit and smoke tests for all core modules (runs on CPU or GPU).

Verifies:
1. CIFAR-style ResNet-18 architecture (3x3 stride-1 stem, no maxpool, output shape).
2. PGD-Linf (CE and TRADES-KL) strictly satisfies [0, 1] pixel bounds and
   L-infinity radius ||x' - x||_inf <= eps, and preserves model train/eval mode.
3. SSIM(x, x) == 1.0 and r(x, x') in [0, 1] with no gradient leakage.
4. Part A and Part B soft labels are valid probability vectors on Delta^{9}.
5. All training steps (Clean, AT-8, Soft-4, Label-r, Label-c, Loss-r, Loss-c)
   produce finite scalar losses and valid parameter gradients.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch

from src.attacks import pgd_linf_attack
from src.config import EPS_8, STEP_2, seed_everything
from src.losses import (
    build_part_a_soft_labels,
    build_part_b_distortion_labels,
    clean_training_step,
    part_a_soft_label_step,
    part_b_distortion_label_step,
    part_c_distortion_loss_step,
    standard_at_step,
)
from src.model import build_resnet18
from src.ssim import compute_distortion_r, ssim_batch


def run_all_tests() -> None:
    """Execute all smoke tests and assert invariants."""
    seed_everything(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = build_resnet18().to(device)
    ref_model = build_resnet18().to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # 1. Architecture check
    assert model.conv1.kernel_size == (3, 3) and model.conv1.stride == (1, 1)
    assert not hasattr(model, "maxpool")

    x = torch.rand(4, 3, 32, 32, device=device)
    y = torch.tensor([0, 3, 7, 9], device=device)
    logits = model(x)
    assert logits.shape == (4, 10), f"Unexpected logits shape: {logits.shape}"

    use_amp = torch.cuda.is_available()
    if use_amp:
        model = model.to(memory_format=torch.channels_last)
        ref_model = ref_model.to(memory_format=torch.channels_last)
        x = x.to(memory_format=torch.channels_last)

    # 2. PGD bounds check (CE and KL) + train mode preservation
    model.train()
    for loss_type in ("ce", "kl"):
        x_adv = pgd_linf_attack(
            model, x, y, eps=EPS_8, step_size=STEP_2, num_steps=3,
            loss_type=loss_type, use_amp=use_amp
        )
        assert model.training, "PGD must restore model.train() mode."
        assert all(p.requires_grad for p in model.parameters()), "PGD must restore param requires_grad."
        assert x_adv.min().item() >= -1e-6 and x_adv.max().item() <= 1.0 + 1e-6
        linf = (x_adv - x).abs().max().item()
        assert linf <= EPS_8 + 1e-6, f"L-inf exceeded eps: {linf} > {EPS_8}"
        assert not x_adv.requires_grad

    # 3. SSIM & distortion r check
    ssim_same = ssim_batch(x, x)
    assert torch.allclose(ssim_same, torch.ones_like(ssim_same), atol=1e-5)
    r, d = compute_distortion_r(x, x_adv, c=0.05)
    assert r.shape == (4,) and d.shape == (4,)
    assert r.min().item() >= 0.0 and r.max().item() <= 1.0
    assert not r.requires_grad

    # 4. Probability simplex checks for Part A & Part B labels
    y_soft_a = build_part_a_soft_labels(ref_model, x_adv, y, lam=0.6, use_amp=use_amp)
    assert y_soft_a.min().item() >= 0.0
    assert torch.allclose(y_soft_a.sum(dim=1), torch.ones(4, device=device), atol=1e-5)

    for mode in ("anchored", "two_way", "three_way", "derivative_gated"):
        for r_test in (r, torch.zeros_like(r), torch.ones_like(r)):
            q_b, r_eff = build_part_b_distortion_labels(
                ref_model, x, x_adv, r_test, mode=mode, y=y, lam=0.6, use_amp=use_amp
            )
            assert torch.isfinite(q_b).all() and torch.isfinite(r_eff).all()
            assert q_b.min().item() >= -1e-6
            assert r_eff.min().item() >= -1e-6 and r_eff.max().item() <= 1.0 + 1e-6
            assert torch.allclose(q_b.sum(dim=1), torch.ones(4, device=device), atol=1e-5)

    # 5. Forward + backward checks for all objectives
    steps = [
        ("Clean", lambda: clean_training_step(model, x, y, use_amp=use_amp)),
        ("AT-8", lambda: standard_at_step(model, x, y, eps=EPS_8, step_size=STEP_2, pgd_steps=2, use_amp=use_amp)),
        ("Soft-4", lambda: part_a_soft_label_step(model, ref_model, x, y, eps=EPS_8, step_size=STEP_2, pgd_steps=2, use_amp=use_amp)),
        ("Label-r-anch", lambda: part_b_distortion_label_step(model, ref_model, x, y, c=0.05, eps=EPS_8, step_size=STEP_2, pgd_steps=2, part_b_mode="anchored", use_amp=use_amp)),
        ("Label-c-anch", lambda: part_b_distortion_label_step(model, ref_model, x, y, c=0.05, eps=EPS_8, step_size=STEP_2, pgd_steps=2, part_b_mode="anchored", constant_r=0.5, use_amp=use_amp)),
        ("Label-r-3way", lambda: part_b_distortion_label_step(model, ref_model, x, y, c=0.05, eps=EPS_8, step_size=STEP_2, pgd_steps=2, part_b_mode="three_way", use_amp=use_amp)),
        ("Label-r-deriv", lambda: part_b_distortion_label_step(model, ref_model, x, y, c=0.05, eps=EPS_8, step_size=STEP_2, pgd_steps=2, part_b_mode="derivative_gated", use_amp=use_amp)),
        ("Loss-r", lambda: part_c_distortion_loss_step(model, x, y, c=0.05, eps=EPS_8, step_size=STEP_2, pgd_steps=2, use_amp=use_amp)),
        ("Loss-c", lambda: part_c_distortion_loss_step(model, x, y, c=0.05, eps=EPS_8, step_size=STEP_2, pgd_steps=2, constant_r=0.5, use_amp=use_amp)),
    ]

    for name, fn in steps:
        model.zero_grad(set_to_none=True)
        loss, info = fn()
        assert torch.isfinite(loss), f"{name} produced non-finite loss: {loss}"
        loss.backward()
        has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert has_grad, f"{name} produced no valid gradients"
        # Reference network must remain completely untouched
        assert all(p.grad is None for p in ref_model.parameters())
        print(f"  [PASS] {name:8s} | loss={info['loss']:.4f}")

    print("All smoke tests passed successfully!")


if __name__ == "__main__":
    run_all_tests()
