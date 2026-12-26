"""CLI script to generate every figure and table for Parts A, B, and C.

Examples:
    python -m scripts.make_tables_and_figures --part A
    python -m scripts.make_tables_and_figures --part all --best-part-a Soft-4 --best-part-b Label-r
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import TABLE1_MODELS
from src.plotting import (
    build_metrics_table,
    build_part_a_probe_table,
    plot_at8_overfitting,
    plot_distortion_extremes,
    plot_distortion_histogram,
    plot_val_pgd10_comparison,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for figure and table generation."""
    parser = argparse.ArgumentParser(
        description="Generate figures (PNG/PDF) and tables (CSV/MD/LaTeX) for Assignment 2."
    )
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--part", type=str, default="all", choices=["A", "B", "C", "all"])
    parser.add_argument(
        "--best-part-a",
        type=str,
        default="Soft-4",
        choices=["Soft-4", "Soft-8"],
        help="Best Part A soft-label model to include in Part B & C comparisons.",
    )
    parser.add_argument(
        "--best-part-b",
        type=str,
        default="Label-r",
        choices=["Label-r", "Label-c"],
        help="Best Part B model to include in Part C comparison.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate requested figures and tables and print Markdown summaries."""
    args = parse_args()
    fig_dir = os.path.join(args.output_dir, "figures")
    tab_dir = os.path.join(args.output_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    if args.part in {"A", "all"}:
        at8_hist = os.path.join(args.output_dir, "checkpoints", "AT-8", "history.json")
        if os.path.exists(at8_hist):
            p = plot_at8_overfitting(args.output_dir, fig_dir)
            print(f"[Part A] Saved figure: {p}")

        df_a = build_metrics_table(
            args.output_dir,
            ["AT-8", "AT-4", "Soft-4", "Soft-8"],
            save_prefix=os.path.join(tab_dir, "table_part_a"),
        )
        if not df_a.empty:
            print("\n=== Part A Comparison Table ===")
            print(df_a.to_string(index=False))

        df_probe = build_part_a_probe_table(
            args.output_dir,
            save_prefix=os.path.join(tab_dir, "table_part_a_ref_probe"),
        )
        if df_probe is not None:
            print("\n=== Part A Task 3 Reference Probe (5,000 train samples vs Soft-4) ===")
            print(df_probe.to_string(index=False))

    if args.part in {"B", "all"}:
        npz_path = os.path.join(args.output_dir, "ssim_probe_samples.npz")
        if os.path.exists(npz_path):
            p1 = plot_distortion_histogram(args.output_dir, fig_dir)
            p2 = plot_distortion_extremes(args.output_dir, fig_dir)
            print(f"[Part B] Saved figures: {p1}, {p2}")

        df_b = build_metrics_table(
            args.output_dir,
            ["AT-8", args.best_part_a, "Label-r", "Label-c"],
            save_prefix=os.path.join(tab_dir, "table_part_b"),
        )
        if not df_b.empty:
            print("\n=== Part B Comparison Table ===")
            print(df_b.to_string(index=False))

    if args.part in {"C", "all"}:
        c_models = ["AT-8", args.best_part_a, args.best_part_b, "Loss-r", "Loss-c"]
        df_c = build_metrics_table(
            args.output_dir,
            c_models,
            save_prefix=os.path.join(tab_dir, "table_part_c"),
        )
        if not df_c.empty:
            print("\n=== Part C Master Comparison Table ===")
            print(df_c.to_string(index=False))

        p_val = plot_val_pgd10_comparison(
            args.output_dir,
            fig_dir,
            model_names=c_models,
            filename="fig_part_c_val_curves",
            title="Validation PGD-10 Accuracy Across Epochs (Part C Summary)",
        )
        print(f"[Part C] Saved figure: {p_val}")

    if args.part == "all":
        df_all = build_metrics_table(
            args.output_dir,
            list(TABLE1_MODELS),
            save_prefix=os.path.join(tab_dir, "table_all_models"),
        )
        if not df_all.empty:
            print("\n=== All Table 1 Models Summary ===")
            print(df_all.to_string(index=False))


if __name__ == "__main__":
    main()
