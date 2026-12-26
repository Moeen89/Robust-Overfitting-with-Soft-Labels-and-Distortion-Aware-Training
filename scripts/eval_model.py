"""CLI script to evaluate a trained model on all Graded Assignment 2 metrics.

Computes on the CIFAR-10 test set:
  (i)  Clean accuracy (best and final checkpoints)
  (ii) PGD-20 robust accuracy at eps=8/255, step=2/255 (best and final)
  (iii) Robust overfitting gap: PGD-20(best) - PGD-20(final)
  (iv) First 1,000 test images (final checkpoint): PGD-20 and AutoAttack

Example:
    python -m scripts.eval_model --model AT-8 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import seed_everything
from src.evaluator import evaluate_model_metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate best and final checkpoints on Clean, PGD-20, and AutoAttack."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model or run name under outputs/checkpoints/<model>/ (e.g., AT-8, Label-r-two_way).",
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--best-ckpt", type=str, default=None)
    parser.add_argument("--final-ckpt", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--aa-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip-autoattack", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-evaluate even if metrics JSON exists.")
    return parser.parse_args()


def main() -> None:
    """Run full evaluation and persist ``outputs/metrics/<model>.json``."""
    args = parse_args()
    seed_everything(args.seed)

    metrics_path = os.path.join(args.output_dir, "metrics", f"{args.model}.json")
    if os.path.exists(metrics_path) and not args.force:
        print(f"[Eval {args.model}] Metrics already exist at {metrics_path}. Skipping (use --force to re-run).")
        return

    ckpt_dir = os.path.join(args.output_dir, "checkpoints", args.model)
    best_ckpt = args.best_ckpt or os.path.join(ckpt_dir, "best.pt")
    final_ckpt = args.final_ckpt or os.path.join(ckpt_dir, "final.pt")

    evaluate_model_metrics(
        model_name=args.model,
        best_ckpt=best_ckpt,
        final_ckpt=final_ckpt,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        device=args.device,
        batch_size=args.batch_size,
        aa_batch_size=args.aa_batch_size,
        num_workers=args.num_workers,
        skip_autoattack=args.skip_autoattack,
    )


if __name__ == "__main__":
    main()
