"""Training objectives for Parts A, B, and C of Graded Assignment 2.

Every objective clearly separates:
1. **Inner maximization** (crafting ``x'`` via PGD-10 with model in ``eval()``
   mode, no parameter gradients).
2. **Constant target/weight computation** (reference predictions ``p_ref(x)``,
   ``p_ref(x')``, and SSIM distortion ``r(x, x')`` computed under
   ``torch.no_grad()`` so no gradient flows into the reference network or SSIM).
3. **Outer minimization** (differentiable loss over model parameters ``theta``).
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attacks import pgd_linf_attack
from src.ssim import compute_distortion_r


def soft_cross_entropy(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Compute batch-mean cross-entropy between logits and probability targets.

    .. math::
        \\mathcal{L}_{\\mathrm{CE}}(z, q) = -\\sum_{k=1}^{K} q_k \\log \\mathrm{softmax}(z)_k

    Args:
        logits: Predicted unnormalized logits of shape ``(B, K)``.
        target_probs: Valid probability vectors of shape ``(B, K)`` (rows sum
            to 1 and are non-negative). Treated as detached targets.

    Returns:
        Scalar mean cross-entropy loss over the batch (in FP32).
    """
    log_probs = F.log_softmax(logits.float(), dim=1)
    return -(target_probs.detach().float() * log_probs).sum(dim=1).mean()


def kl_divergence_per_sample(
    target_probs: torch.Tensor, student_logits: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Compute per-sample ``D_KL(target_probs || softmax(student_logits))``.

    .. math::
        D_{\\mathrm{KL}}(q \\,\\|\\, p_\\theta) =
        \\sum_{k=1}^{K} q_k \\big(\\log(q_k + \\epsilon) - \\log p_{\\theta,k}\\big)

    Args:
        target_probs: Reference/target probability tensor of shape ``(B, K)``
            (detached; treated as a constant).
        student_logits: Unnormalized logits of shape ``(B, K)`` from ``f_theta``.
        eps: Numerical floor for ``log(q_k)``.

    Returns:
        1D FP32 tensor of shape ``(B,)`` with non-negative KL divergence per sample.
    """
    q = target_probs.detach().float()
    log_q = torch.log(torch.clamp(q, min=eps))
    log_p = F.log_softmax(student_logits.float(), dim=1)
    return (q * (log_q - log_p)).sum(dim=1)


# ---------------------------------------------------------------------------
# Baseline: Clean Training & Standard Adversarial Training (AT-8 / AT-4)
# ---------------------------------------------------------------------------


def clean_training_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standard empirical risk minimization on clean CIFAR-10 images.

    Args:
        model: Classifier ``f_theta`` in ``train()`` mode.
        x: Clean images of shape ``(B, 3, 32, 32)`` in ``[0, 1]``.
        y: Ground-truth labels of shape ``(B,)``.
        use_amp: If True and on CUDA, run forward pass in FP16 autocast.

    Returns:
        Tuple ``(loss, metrics_dict)``.
    """
    amp_enabled = bool(use_amp and x.is_cuda)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits = model(x)
    logits_f = logits.float()
    loss = F.cross_entropy(logits_f, y)
    acc = (logits_f.argmax(dim=1) == y).float().mean().item()
    return loss, {"loss": loss.item(), "train_acc": acc}


def standard_at_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    step_size: float,
    pgd_steps: int = 10,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standard Madry et al. (2018) adversarial training step (Eq. 1).

    - **Inner maximization**: PGD-10 with hard label ``y``.
    - **Outer minimization**: ``L_CE(f_theta(x'), y)`` with ``x'`` treated as a
      constant (no gradient through PGD steps).

    Args:
        model: Classifier ``f_theta`` in ``train()`` mode.
        x: Clean images of shape ``(B, 3, 32, 32)`` in ``[0, 1]``.
        y: Ground-truth labels of shape ``(B,)``.
        eps: L-infinity budget (``8/255`` for AT-8, ``4/255`` for AT-4).
        step_size: PGD step size (``2/255`` for AT-8, ``1/255`` for AT-4).
        pgd_steps: Number of PGD steps (10).
        use_amp: If True and on CUDA, use FP16 autocast for convolutions.

    Returns:
        Tuple ``(loss, metrics_dict)`` including batch PGD-10 training accuracy.
    """
    amp_enabled = bool(use_amp and x.is_cuda)
    x_adv = pgd_linf_attack(
        model, x, y, eps=eps, step_size=step_size, num_steps=pgd_steps,
        random_start=True, loss_type="ce", use_amp=amp_enabled
    )
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits_adv = model(x_adv)
    logits_f = logits_adv.float()
    loss = F.cross_entropy(logits_f, y)
    adv_acc = (logits_f.argmax(dim=1) == y).float().mean().item()
    return loss, {"loss": loss.item(), "train_pgd10_acc": adv_acc}


# ---------------------------------------------------------------------------
# Part A: Soft Labels from a Reference Network (Soft-4, Soft-8)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_part_a_soft_labels(
    ref_model: nn.Module,
    x_adv: torch.Tensor,
    y: torch.Tensor,
    num_classes: int = 10,
    lam: float = 0.6,
    temperature: float = 1.0,
    use_amp: bool = False,
) -> torch.Tensor:
    """Build Part A convex-combination soft labels from a fixed reference model.

    .. math::
        \\tilde{y}(x', y) = (1 - \\lambda)\\, e_y + \\lambda\\, p_{\\mathrm{ref}}(x')

    where :math:`p_{\\mathrm{ref}}(x') = \\mathrm{softmax}(f_{\\theta_{\\mathrm{ref}}}(x') / T)`.
    Because :math:`e_y \\in \\Delta^{K-1}`, :math:`p_{\\mathrm{ref}}(x') \\in \\Delta^{K-1}`,
    and :math:`\\lambda \\in [0, 1]`, :math:`\\tilde{y}(x', y)` is guaranteed to
    be a valid probability vector. Evaluated inside ``torch.no_grad()`` so both
    ``x'`` and ``f_{\\theta_ref}`` are treated as constants.

    Args:
        ref_model: Fixed pretrained reference classifier in ``eval()`` mode.
        x_adv: Adversarial images ``x'`` of shape ``(B, 3, 32, 32)``.
        y: Ground-truth integer labels of shape ``(B,)``.
        num_classes: Number of classes ``K`` (10).
        lam: Mixing weight on ``p_ref(x')`` in ``[0, 1]`` (default 0.6).
        temperature: Softmax temperature ``T`` (default 1.0).
        use_amp: If True and on CUDA, run reference forward in FP16 autocast.

    Returns:
        Detached FP32 soft-label probability tensor of shape ``(B, K)``.
    """
    amp_enabled = bool(use_amp and x_adv.is_cuda)
    one_hot = F.one_hot(y, num_classes=num_classes).float()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        ref_logits = ref_model(x_adv)
    p_ref = F.softmax(ref_logits.float() / temperature, dim=1)
    return (1.0 - lam) * one_hot + lam * p_ref


def part_a_soft_label_step(
    model: nn.Module,
    ref_model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    step_size: float,
    pgd_steps: int = 10,
    lam: float = 0.6,
    temperature: float = 1.0,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Training step for Part A soft-label adversarial training (Soft-4 / Soft-8).

    - **Inner maximization** (uses hard label ``y``):
      ``x' = argmax_{||x' - x||_inf <= eps} L_CE(f_theta(x'), y)``
      The adversary attacks the true label ``y`` to maintain full attack strength.
    - **Constants (no gradient)**: ``x'``, ``theta_ref``, ``p_ref(x')``, and the
      constructed soft label ``y_tilde(x', y)``.
    - **Outer minimization** (uses soft label ``y_tilde(x', y)``):
      ``min_theta E[ L_CE(f_theta(x'), stopgrad(y_tilde(x', y))) ]``

    Args:
        model: Student classifier ``f_theta`` in ``train()`` mode.
        ref_model: Fixed reference network ``f_{theta_ref}`` in ``eval()`` mode.
        x: Clean images of shape ``(B, 3, 32, 32)`` in ``[0, 1]``.
        y: Ground-truth labels of shape ``(B,)``.
        eps: L-infinity budget (``8/255``).
        step_size: PGD step size (``2/255``).
        pgd_steps: Number of PGD steps (10).
        lam: Weight on ``p_ref(x')`` in the soft label.
        temperature: Softmax temperature on reference logits.
        use_amp: If True and on CUDA, use FP16 autocast for convolutions.

    Returns:
        Tuple ``(loss, metrics_dict)``.
    """
    amp_enabled = bool(use_amp and x.is_cuda)
    x_adv = pgd_linf_attack(
        model, x, y, eps=eps, step_size=step_size, num_steps=pgd_steps,
        random_start=True, loss_type="ce", use_amp=amp_enabled
    )
    soft_targets = build_part_a_soft_labels(
        ref_model, x_adv, y, num_classes=10, lam=lam, temperature=temperature, use_amp=amp_enabled
    )
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits_adv = model(x_adv)
    logits_f = logits_adv.float()
    loss = soft_cross_entropy(logits_f, soft_targets)
    adv_acc = (logits_f.argmax(dim=1) == y).float().mean().item()
    return loss, {"loss": loss.item(), "train_pgd10_acc": adv_acc}


# ---------------------------------------------------------------------------
# Part B: Distortion-Aware Labels (Label-r, Label-c) — TRADES-inspired
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_part_b_distortion_labels(
    ref_model: nn.Module,
    x: torch.Tensor,
    x_adv: torch.Tensor,
    r: torch.Tensor,
    mode: Literal["anchored", "two_way", "three_way", "derivative_gated"] = "anchored",
    y: Optional[torch.Tensor] = None,
    lam: float = 0.6,
    num_classes: int = 10,
    eps_num: float = 1e-6,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build Part B distortion-aware soft labels on the probability simplex.

    Supports four formulations selectable via ``mode``:

    1. ``"anchored"`` *(default — ground-truth anchored distortion blend)*:
       .. math::
           q_r(x, x', y) = (1 - \\lambda)\\,e_y
           + \\lambda\\Big((1 - r)\\, p_{\\mathrm{ref}}(x) + r\\, p_{\\mathrm{ref}}(x')\\Big)
       Reduces to the Part A soft label at ``r = 1`` and shifts to the cleaner
       reference prediction ``p_ref(x)`` as ``r -> 0``, while always keeping
       ``(1 - lam) e_y`` to guard against reference misclassifications.

    2. ``"two_way"``:
       .. math::
           q_r(x, x') = (1 - r)\\, p_{\\mathrm{ref}}(x) + r\\, p_{\\mathrm{ref}}(x')

    3. ``"three_way"``:
       .. math::
           q_r(x, x', y) = (1 - r)\\big((1 - \\lambda)e_y + \\lambda\\, p_{\\mathrm{ref}}(x)\\big)
                           + r\\, p_{\\mathrm{ref}}(x')

    4. ``"derivative_gated"`` (perceptual Lipschitz derivative-gated 3-Way B):
       With :math:`\\delta_2 = \\tfrac{1}{2}\\|p_{\\mathrm{ref}}(x) - p_{\\mathrm{ref}}(x')\\|_1`
       and :math:`\\tilde{r} = r \\exp(-\\delta_2 / (r + \\epsilon)) \\in [0, r]`:
       .. math::
           q_r(x, x', y) = (1 - \\tilde{r})\\big((1 - \\lambda)e_y + \\lambda\\, p_{\\mathrm{ref}}(x)\\big)
                           + \\tilde{r}\\, p_{\\mathrm{ref}}(x')

    Validity proof:
        In all four modes, every component (``e_y``, ``p_ref(x)``,
        ``p_ref(x')``) lies in ``Delta^{K-1}`` and all convex mixing weights are
        non-negative and sum strictly to 1, guaranteeing ``q_r in Delta^{K-1}``.

    Args:
        ref_model: Fixed reference network in ``eval()`` mode.
        x: Clean images of shape ``(B, 3, 32, 32)``.
        x_adv: Adversarial images of shape ``(B, 3, 32, 32)``.
        r: Per-sample (or constant ``r_bar``) distortion tensor of shape ``(B,)``
            in ``[0, 1]``.
        mode: Formulation name (``"anchored"``, ``"two_way"``, ``"three_way"``,
            or ``"derivative_gated"``).
        y: Ground-truth integer labels of shape ``(B,)``.
        lam: Mixing weight on reference predictions vs. ``e_y`` (default 0.6).
        num_classes: Number of classes ``K`` (10).
        eps_num: Numerical stabilizer in ``delta_2 / (r + eps_num)``.
        use_amp: If True and on CUDA, run reference forward in FP16 autocast.

    Returns:
        Tuple ``(q_r, r_eff)`` where ``q_r`` is a detached probability tensor of
        shape ``(B, K)`` and ``r_eff`` is the effective weight on
        ``p_ref(x')`` of shape ``(B,)``.
    """
    amp_enabled = bool(use_amp and x.is_cuda)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        p_ref_clean = F.softmax(ref_model(x).float(), dim=1)
        p_ref_adv = F.softmax(ref_model(x_adv).float(), dim=1)
    r_vec = r.detach().float()

    if mode == "two_way":
        r_eff = r_vec
        r_col = r_eff.view(-1, 1)
        q_r = (1.0 - r_col) * p_ref_clean + r_col * p_ref_adv
        return q_r, r_eff

    if y is None:
        raise ValueError(f"mode={mode!r} requires ground-truth labels y.")

    one_hot = F.one_hot(y, num_classes=num_classes).float()

    if mode == "anchored":
        r_eff = r_vec
        r_col = r_eff.view(-1, 1)
        ref_blend = (1.0 - r_col) * p_ref_clean + r_col * p_ref_adv
        q_r = (1.0 - lam) * one_hot + lam * ref_blend
        return q_r, r_eff

    clean_blend = (1.0 - lam) * one_hot + lam * p_ref_clean

    if mode == "three_way":
        r_eff = r_vec
    elif mode == "derivative_gated":
        delta_2 = 0.5 * (p_ref_clean - p_ref_adv).abs().sum(dim=1)
        exponent = torch.clamp(-delta_2 / (r_vec + eps_num), min=-50.0, max=0.0)
        r_eff = r_vec * torch.exp(exponent)
    else:
        raise ValueError(f"Unknown Part B mode: {mode!r}")

    r_col = r_eff.view(-1, 1)
    q_r = (1.0 - r_col) * clean_blend + r_col * p_ref_adv
    return q_r, r_eff


def part_b_distortion_label_step(
    model: nn.Module,
    ref_model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    c: float,
    eps: float,
    step_size: float,
    pgd_steps: int = 10,
    beta: float = 6.0,
    part_b_mode: Literal["anchored", "two_way", "three_way", "derivative_gated"] = "anchored",
    part_b_normalized: bool = True,
    inner_attack: Literal["ce", "kl"] = "ce",
    soft_lambda: float = 0.6,
    constant_r: float | None = None,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Training step for Part B distortion-aware labels (Label-r / Label-c).

    Combines a TRADES-style clean + KL trade-off (Zhang et al., 2019) with
    full-strength hard-label CE PGD-10 inner maximization and distortion-aware
    reference labels ``q_r`` from :func:`build_part_b_distortion_labels`:

    - **Inner maximization** (default hard-label CE PGD-10, matching AT-8 & Soft-4):
      ``x' = argmax_{||x' - x||_inf <= eps} L_CE(f_theta(x'), y)``
    - **Constants (no gradient)**: ``x'``, ``r(x, x')`` (or constant ``r_bar``),
      ``p_ref(x)``, ``p_ref(x')``, and ``q_r``.
    - **Outer minimization** (normalized 1:6 TRADES trade-off when ``part_b_normalized=True``):
      ``min_theta (1 / (1 + beta)) L_CE(f_theta(x), e_y) + (beta / (1 + beta)) D_KL(stopgrad(q_r) || p_theta(x'))``
      Normalizing weights to sum to 1 preserves the exact gradient scale and
      weight-decay ratio of the common SGD schedule (``lr=0.1, wd=5e-4``) and
      prevents early-epoch stalling.

    Args:
        model: Student classifier ``f_theta`` in ``train()`` mode.
        ref_model: Fixed reference network chosen from Part A in ``eval()`` mode.
        x: Clean images of shape ``(B, 3, 32, 32)`` in ``[0, 1]``.
        y: Ground-truth labels of shape ``(B,)``.
        c: Fixed 95th-percentile SSIM normalization constant.
        eps: L-infinity budget (``8/255``).
        step_size: PGD step size (``2/255``).
        pgd_steps: Number of PGD steps (10).
        beta: TRADES robustness-to-clean ratio (default 6.0 -> 1/7 clean, 6/7 robust).
        part_b_mode: Label construction variant (default ``"anchored"``).
        part_b_normalized: If True, normalize clean/robust weights by ``1 + beta``.
        inner_attack: Inner PGD-10 objective (``"ce"`` default, or ``"kl"``).
        soft_lambda: Mixing weight on reference predictions vs. ``e_y`` (default 0.6).
        constant_r: If provided (``Label-c`` control), use this constant scalar
            ``r_bar`` instead of per-sample ``r(x, x')``.
        use_amp: If True and on CUDA, use FP16 autocast for convolutions.

    Returns:
        Tuple ``(loss, metrics_dict)``.
    """
    amp_enabled = bool(use_amp and x.is_cuda)
    x_adv = pgd_linf_attack(
        model, x, y, eps=eps, step_size=step_size, num_steps=pgd_steps,
        random_start=True, loss_type=inner_attack, use_amp=amp_enabled
    )
    if constant_r is not None:
        r = torch.full((x.size(0),), float(constant_r), device=x.device, dtype=torch.float32)
    else:
        r, _ = compute_distortion_r(x, x_adv, c=c)

    q_r, r_eff = build_part_b_distortion_labels(
        ref_model,
        x,
        x_adv,
        r,
        mode=part_b_mode,
        y=y,
        lam=soft_lambda,
        use_amp=amp_enabled,
    )

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits_clean = model(x)
        logits_adv = model(x_adv)

    logits_clean_f = logits_clean.float()
    logits_adv_f = logits_adv.float()
    loss_clean = F.cross_entropy(logits_clean_f, y)
    loss_robust = kl_divergence_per_sample(q_r, logits_adv_f).mean()

    if part_b_normalized:
        w_clean = 1.0 / (1.0 + beta)
        w_robust = beta / (1.0 + beta)
        loss = w_clean * loss_clean + w_robust * loss_robust
    else:
        loss = loss_clean + beta * loss_robust

    adv_acc = (logits_adv_f.argmax(dim=1) == y).float().mean().item()
    return loss, {
        "loss": loss.item(),
        "loss_clean": loss_clean.item(),
        "loss_robust": loss_robust.item(),
        "mean_r": r.mean().item(),
        "mean_r_eff": r_eff.mean().item(),
        "train_pgd10_acc": adv_acc,
    }


# ---------------------------------------------------------------------------
# Part C: Distortion-Aware Loss (Loss-r, Loss-c) — Full Distortion-Aware MART
# ---------------------------------------------------------------------------


def part_c_distortion_loss_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    c: float,
    eps: float,
    step_size: float,
    pgd_steps: int = 10,
    w_min: float = 0.5,
    kl_lambda: float = 8.0,
    constant_r: float | None = None,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Training step for Part C distortion-aware loss (Loss-r / Loss-c).

    Keeps the hard label ``e_y`` and uses NO reference network. Extends the full
    MART objective (Wang et al., 2020) — Boosted Cross-Entropy (``BCE``) plus
    misclassification-weighted KL inconsistency ``(1 - p_theta(x)_y) * KL`` —
    with per-sample SSIM distortion ``r = r(x, x') in [0, 1]``:

    .. math::
        \\mathrm{BCE}(p_\\theta(x'), y) = -\\log p_\\theta(x')_y
        - \\log\\!\\Big(1 - \\max_{k \\neq y} p_\\theta(x')_k\\Big)

    .. math::
        w(r) = w_{\\min} + (1 - w_{\\min})(1 - r) \\in [w_{\\min}, 1]

    .. math::
        \\mathcal{L}_{\\mathrm{Loss\\text{-}r}}(\\theta) =
        \\mathbb{E}\\Big[
            w(r)\\,\\mathrm{BCE}(p_\\theta(x'), y)
            + \\lambda\\,(1 - r)\\,\\mathrm{KL}(p_\\theta(x) \\,\\|\\, p_\\theta(x'))
              \\cdot \\big(1 - p_\\theta(x)_y\\big)
        \\Big]

    Safeguards against failure modes of downweighting visibly distorted samples:
        1. **Positive floor ``w_min > 0`` (default 0.5)**: Prevents complete
           gradient vanishing on the top-5% most-distorted samples (``r = 1``),
           avoiding blind spots against high-distortion attacks while relaxing
           BCE memorization pressure by half.
        2. **BCE stability offset ``1.0001 - max_wrong_prob``**: Matches
           official MART to keep ``log(1 - max_{k != y} p_k)`` finite with
           non-zero gradients even when a wrong class approaches probability 1.
        3. **Detached ``r`` and standard hard-label PGD-10 inner max**: Prevents
           optimization or the adversary from gaming SSIM distortion ``r``.

    Args:
        model: Classifier ``f_theta`` in ``train()`` mode.
        x: Clean images of shape ``(B, 3, 32, 32)`` in ``[0, 1]``.
        y: Ground-truth labels of shape ``(B,)``.
        c: Fixed 95th-percentile SSIM normalization constant.
        eps: L-infinity budget (``8/255``).
        step_size: PGD step size (``2/255``).
        pgd_steps: Number of PGD steps (10).
        w_min: Minimum weight floor on adversarial BCE when ``r = 1`` (default 0.5).
        kl_lambda: Coefficient on distortion-gated MART inconsistency (default 8.0).
        constant_r: If provided (``Loss-c`` control), replace per-sample ``r``
            with constant ``r_bar``.
        use_amp: If True and on CUDA, use FP16 autocast for convolutions.

    Returns:
        Tuple ``(loss, metrics_dict)``.
    """
    amp_enabled = bool(use_amp and x.is_cuda)
    x_adv = pgd_linf_attack(
        model, x, y, eps=eps, step_size=step_size, num_steps=pgd_steps,
        random_start=True, loss_type="ce", use_amp=amp_enabled
    )
    if constant_r is not None:
        r = torch.full((x.size(0),), float(constant_r), device=x.device, dtype=torch.float32)
    else:
        r, _ = compute_distortion_r(x, x_adv, c=c)
    r = r.detach()

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits_clean = model(x)
        logits_adv = model(x_adv)

    logits_clean_f = logits_clean.float()
    logits_adv_f = logits_adv.float()

    # Term 1: MART Boosted Cross-Entropy (BCE) on x_adv
    batch_idx = torch.arange(y.size(0), device=y.device)
    adv_probs = F.softmax(logits_adv_f, dim=1)
    top2 = torch.argsort(adv_probs, dim=1)[:, -2:]
    max_wrong_cls = torch.where(top2[:, -1] == y, top2[:, -2], top2[:, -1])
    max_wrong_prob = adv_probs[batch_idx, max_wrong_cls]
    ce_adv = F.cross_entropy(logits_adv_f, y, reduction="none")
    bce_adv = ce_adv - torch.log(torch.clamp(1.0001 - max_wrong_prob, min=1e-4))

    # Term 2: MART misclassification-weighted KL inconsistency KL(p(x) || p(x')) * (1 - p(x)_y)
    nat_probs = F.softmax(logits_clean_f, dim=1)
    true_probs = nat_probs[batch_idx, y]
    log_nat = torch.log(torch.clamp(nat_probs, min=1e-8))
    log_adv = F.log_softmax(logits_adv_f, dim=1)
    kl_vec = (nat_probs * (log_nat - log_adv)).sum(dim=1)

    w_r = w_min + (1.0 - w_min) * (1.0 - r)
    per_sample_loss = w_r * bce_adv + kl_lambda * (1.0 - r) * kl_vec * (1.0 - true_probs)
    loss = per_sample_loss.mean()

    adv_acc = (logits_adv_f.argmax(dim=1) == y).float().mean().item()
    return loss, {
        "loss": loss.item(),
        "bce_adv": bce_adv.mean().item(),
        "kl": kl_vec.mean().item(),
        "mean_r": r.mean().item(),
        "train_pgd10_acc": adv_acc,
    }
