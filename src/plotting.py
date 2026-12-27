"""Publication-quality figure and table generators for Graded Assignment 2.

Produces every figure and table required in Parts A, B, and C:
- ``fig_part_a_at8_overfitting.pdf/.png``: AT-8 train vs. val PGD-10 accuracy.
- ``fig_part_b_r_histogram.pdf/.png``: Histogram of distortion ``r(x, x')``.
- ``fig_part_b_extremes.pdf/.png``: Clean ``x`` and adversarial ``x'`` for the
  3 smallest and 3 largest ``1 - SSIM(x, x')`` images.
- ``fig_part_c_val_curves.pdf/.png``: Validation PGD-10 accuracy across epochs
  for AT-8, best Part A, best Part B, Loss-r, and Loss-c.
- Formatted Markdown, CSV, and LaTeX tables for Parts A, B, C, and all Table 1
  models.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CIFAR10_CLASSES


def _load_history(output_dir: str, model_name: str) -> Dict:
    """Load training history JSON for ``model_name``."""
    path = os.path.join(output_dir, "checkpoints", model_name, "history.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_metrics(output_dir: str, model_name: str) -> Optional[Dict]:
    """Load evaluation metrics JSON for ``model_name`` if it exists."""
    path = os.path.join(output_dir, "metrics", f"{model_name}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame to GitHub-flavored Markdown without requiring tabulate."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = [str(c) for c in df.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in df.iterrows():
            vals = ["N/A" if pd.isna(v) else str(v) for v in row]
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)


def _save_fig(fig: plt.Figure, out_base: str) -> None:
    """Save figure as both 300-DPI PNG and vector PDF."""
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_at8_overfitting(output_dir: str, fig_dir: str) -> str:
    """Plot Part A Task 1: AT-8 training and validation PGD-10 accuracy vs epoch.

    Annotates learning-rate decay milestones (epochs 20 and 30), peak validation
    checkpoint, and the test-set robust overfitting gap (if evaluated).

    Args:
        output_dir: Root outputs directory containing ``checkpoints/AT-8``.
        fig_dir: Directory where ``fig_part_a_at8_overfitting.{png,pdf}`` are saved.

    Returns:
        Path to the saved PNG file.
    """
    hist = _load_history(output_dir, "AT-8")
    epochs = [row["epoch"] for row in hist["history"]]
    train_pgd = [row["train_pgd10_acc"] * 100.0 for row in hist["history"]]
    val_pgd = [row["val_pgd10_acc"] * 100.0 for row in hist["history"]]
    best_ep = hist["best_epoch"]
    best_val = hist["best_val_metric"] * 100.0

    metrics = _load_metrics(output_dir, "AT-8")

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(epochs, train_pgd, label="Train PGD-10", color="#1f77b4", linewidth=2.0)
    ax.plot(epochs, val_pgd, label="Validation PGD-10", color="#d62728", linewidth=2.0)

    for m in (20, 30):
        ax.axvline(m, color="gray", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.text(m + 0.4, min(val_pgd) + 1.5, f"LR / 10\n(ep {m})", fontsize=8.5, color="#444444")

    ax.scatter([best_ep], [best_val], color="#d62728", zorder=5, s=45, label=f"Best val (ep {best_ep}: {best_val:.1f}%)")

    title = "AT-8 Robust Overfitting: Train vs. Validation PGD-10 Accuracy"
    if metrics is not None:
        gap_pct = metrics["overfitting_gap"] * 100.0
        title += f"\n(Test PGD-20 Overfitting Gap: {gap_pct:+.2f} pp)"

    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("PGD-10 Accuracy (%)", fontsize=10.5)
    ax.set_xlim(1, max(epochs))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5)

    out_base = os.path.join(fig_dir, "fig_part_a_at8_overfitting")
    _save_fig(fig, out_base)
    return f"{out_base}.png"


def plot_distortion_histogram(output_dir: str, fig_dir: str) -> str:
    """Plot Part B Task 2: Histogram of distortion ``r(x, x')`` over 5,000 samples.

    Args:
        output_dir: Root outputs directory containing ``ssim_probe_samples.npz``.
        fig_dir: Output figure directory.

    Returns:
        Path to the saved PNG file.
    """
    npz_path = os.path.join(output_dir, "ssim_probe_samples.npz")
    data = np.load(npz_path)
    r_arr = data["r"]
    c_val = float(data["c"])
    r_bar = float(data["r_bar"])
    frac_clipped = float(np.mean(r_arr >= 1.0 - 1e-8)) * 100.0

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.hist(r_arr, bins=40, range=(0.0, 1.0), color="#2a9d8f", edgecolor="white", alpha=0.88)
    ax.axvline(r_bar, color="#e76f51", linestyle="--", linewidth=2.0, label=f"Mean $\\bar{{r}}$ = {r_bar:.4f}")

    ax.set_title(
        f"Distribution of Distortion $r(x, x')$ on 5,000 Training Images (AT-8 PGD-10)\n"
        f"$c = {c_val:.5f}$ (95th pct of $1 - \\mathrm{{SSIM}}$), {frac_clipped:.1f}% clipped at $r=1$",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("Normalized Distortion $r(x, x')$", fontsize=10.5)
    ax.set_ylabel("Number of Images", fontsize=10.5)
    ax.set_xlim(0.0, 1.02)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5)

    out_base = os.path.join(fig_dir, "fig_part_b_r_histogram")
    _save_fig(fig, out_base)
    return f"{out_base}.png"


def plot_distortion_extremes(output_dir: str, fig_dir: str) -> str:
    """Plot Part B Task 2: 3 smallest and 3 largest ``1 - SSIM(x, x')`` images.

    Displays clean ``x`` and adversarial ``x'`` side-by-side in two panels
    (smallest distortion on top, largest distortion on bottom), annotated with
    CIFAR-10 class name, ``1 - SSIM(x, x')``, and clipped ``r(x, x')``.

    Args:
        output_dir: Root outputs directory containing ``ssim_probe_samples.npz``.
        fig_dir: Output figure directory.

    Returns:
        Path to the saved PNG file.
    """
    npz_path = os.path.join(output_dir, "ssim_probe_samples.npz")
    data = np.load(npz_path)

    fig, axes = plt.subplots(2, 6, figsize=(12.4, 5.5))
    groups = [
        ("Smallest $1 - \\mathrm{SSIM}(x, x')$", "smallest"),
        ("Largest $1 - \\mathrm{SSIM}(x, x')$", "largest"),
    ]

    for row_idx, (row_title, prefix) in enumerate(groups):
        clean_imgs = data[f"{prefix}_clean"]
        adv_imgs = data[f"{prefix}_adv"]
        labels = data[f"{prefix}_labels"]
        d_vals = data[f"{prefix}_d"]
        r_vals = data[f"{prefix}_r"]

        for i in range(3):
            cls_name = CIFAR10_CLASSES[int(labels[i])]
            ax_clean = axes[row_idx, 2 * i]
            ax_adv = axes[row_idx, 2 * i + 1]

            img_c = np.clip(np.transpose(clean_imgs[i], (1, 2, 0)), 0.0, 1.0)
            img_a = np.clip(np.transpose(adv_imgs[i], (1, 2, 0)), 0.0, 1.0)

            ax_clean.imshow(img_c)
            ax_clean.set_title(f"$x$ ({cls_name})", fontsize=9, pad=6)
            ax_clean.set_xticks([])
            ax_clean.set_yticks([])

            ax_adv.imshow(img_a)
            ax_adv.set_title(
                f"$x'$ ($1-\\mathrm{{SSIM}}={d_vals[i]:.4f}$\n$r={r_vals[i]:.2f}$)",
                fontsize=8.5,
                pad=6,
            )
            ax_adv.set_xticks([])
            ax_adv.set_yticks([])

        axes[row_idx, 0].set_ylabel(row_title, fontsize=10, fontweight="bold")

    fig.suptitle(
        "Clean ($x$) vs. PGD-10 Adversarial ($x'$) Extremes Ranked by $1 - \\mathrm{SSIM}(x, x')$",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], h_pad=1.8)
    out_base = os.path.join(fig_dir, "fig_part_b_extremes")
    _save_fig(fig, out_base)
    return f"{out_base}.png"


def plot_val_pgd10_comparison(
    output_dir: str,
    fig_dir: str,
    model_names: Sequence[str],
    filename: str = "fig_part_c_val_curves",
    title: str = "Validation PGD-10 Accuracy Across Epochs",
) -> str:
    """Plot validation PGD-10 accuracy curves across epochs for selected models.

    Args:
        output_dir: Root outputs directory containing model ``history.json`` files.
        fig_dir: Output figure directory.
        model_names: Ordered sequence of model names to overlay.
        filename: Base output filename (without extension).
        title: Plot title.

    Returns:
        Path to the saved PNG file.
    """
    palette = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    for idx, name in enumerate(model_names):
        hist_path = os.path.join(output_dir, "checkpoints", name, "history.json")
        if not os.path.exists(hist_path):
            continue
        hist = _load_history(output_dir, name)
        epochs = [row["epoch"] for row in hist["history"]]
        val_pgd = [row["val_pgd10_acc"] * 100.0 for row in hist["history"]]
        color = palette[idx % len(palette)]
        linestyle = "--" if name.endswith("-c") else "-"
        ax.plot(epochs, val_pgd, label=name, color=color, linestyle=linestyle, linewidth=2.0)

    for m in (20, 30):
        ax.axvline(m, color="gray", linestyle=":", linewidth=1.0, alpha=0.8)

    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("Validation PGD-10 Accuracy (%)", fontsize=10.5)
    ax.set_xlim(1, 40)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5, ncol=2)

    out_base = os.path.join(fig_dir, filename)
    _save_fig(fig, out_base)
    return f"{out_base}.png"


def build_metrics_table(
    output_dir: str,
    model_names: Sequence[str],
    save_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Assemble a formatted comparison table from saved model metrics JSONs.

    Args:
        output_dir: Root outputs directory containing ``metrics/<model>.json``.
        model_names: Ordered list of models to include as rows.
        save_prefix: If provided, writes ``<save_prefix>.csv``,
            ``<save_prefix>.md``, and ``<save_prefix>.tex``.

    Returns:
        Pandas DataFrame with percentages rounded to 2 decimal places.
    """
    rows = []
    for name in model_names:
        m = _load_metrics(output_dir, name)
        if m is None:
            continue
        aa_val = (
            round(m["final_autoattack_1k_acc"] * 100.0, 2)
            if m.get("final_autoattack_1k_acc") is not None
            else None
        )
        rows.append(
            {
                "Model": name,
                "Best Ep": m.get("best_epoch"),
                "Best Clean (%)": round(m["best_clean_acc"] * 100.0, 2),
                "Best PGD-20 (%)": round(m["best_pgd20_acc"] * 100.0, 2),
                "Final Clean (%)": round(m["final_clean_acc"] * 100.0, 2),
                "Final PGD-20 (%)": round(m["final_pgd20_acc"] * 100.0, 2),
                "Gap (pp)": round(m["overfitting_gap"] * 100.0, 2),
                "1k PGD-20 (%)": round(m["final_pgd20_1k_acc"] * 100.0, 2),
                "1k AutoAttack (%)": aa_val,
            }
        )

    df = pd.DataFrame(rows)
    if save_prefix and not df.empty:
        os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
        df.to_csv(f"{save_prefix}.csv", index=False)
        with open(f"{save_prefix}.md", "w", encoding="utf-8") as f:
            f.write(_df_to_markdown(df) + "\n")
        with open(f"{save_prefix}.tex", "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, float_format="%.2f"))
    return df


def build_part_a_probe_table(
    output_dir: str,
    save_prefix: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Format the Part A Task 3 reference probe results as a DataFrame.

    Args:
        output_dir: Root outputs directory containing
            ``metrics/part_a_reference_probe.json``.
        save_prefix: If provided, saves ``.csv``, ``.md``, and ``.tex``.

    Returns:
        DataFrame or None if the probe JSON does not exist yet.
    """
    path = os.path.join(output_dir, "metrics", "part_a_reference_probe.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for ref_name, vals in data.items():
        rows.append(
            {
                "Reference": ref_name,
                "Clean x Acc (%)": round(vals["clean_acc"] * 100.0, 2),
                "Clean x Mean p_ref(y)": round(vals["clean_true_prob"], 4),
                "Adv x' Acc (%)": round(vals["adv_acc"] * 100.0, 2),
                "Adv x' Mean p_ref(y)": round(vals["adv_true_prob"], 4),
            }
        )

    df = pd.DataFrame(rows)
    if save_prefix:
        os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
        df.to_csv(f"{save_prefix}.csv", index=False)
        with open(f"{save_prefix}.md", "w", encoding="utf-8") as f:
            f.write(_df_to_markdown(df) + "\n")
        with open(f"{save_prefix}.tex", "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, float_format="%.4f"))
    return df
