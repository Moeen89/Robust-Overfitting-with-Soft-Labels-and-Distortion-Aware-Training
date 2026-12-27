"""CLI entrypoint to train any single model in Graded Assignment 2.

Examples:
    python -m scripts.train --model AT-8 --device cuda:0
    python -m scripts.train --model Soft-4 --ref-ckpt outputs/checkpoints/AT-4/best.pt --device cuda:0
    python -m scripts.train --model Label-r --ref-ckpt outputs/checkpoints/AT-4/best.pt --ssim-stats outputs/ssim_stats.json --device cuda:0
    python -m scripts.train --model Loss-r --ssim-stats outputs/ssim_stats.json --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow direct invocation via `python scripts/train.py` as well as `python -m scripts.train`.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import ALL_MODELS, TrainConfig
from src.trainer import train_model


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-model training."""
    parser = argparse.ArgumentParser(
        description="Train a CIFAR-10 ResNet-18 model for Graded Assignment 2."
    )
    parser.add_argument("--model", type=str, required=True, choices=list(ALL_MODELS))
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=2)

    # Part A / B / C method hyperparameters.
    parser.add_argument("--ref-ckpt", type=str, default=None, help="Path to fixed reference checkpoint.")
    parser.add_argument("--ssim-stats", type=str, default=None, help="Path to ssim_stats.json.")
    parser.add_argument("--soft-lambda", type=float, default=0.6, help="Part A/B mixing weight on p_ref.")
    parser.add_argument("--soft-temp", type=float, default=1.0, help="Part A reference softmax temperature.")
    parser.add_argument("--label-beta", type=float, default=6.0, help="Part B TRADES robustness ratio (default 6.0 -> 1/7 clean, 6/7 robust).")
    parser.add_argument(
        "--part-b-mode",
        type=str,
        default="anchored",
        choices=["anchored", "two_way", "three_way", "derivative_gated"],
        help="Part B soft-label formulation: anchored (default), two_way, three_way, or derivative_gated.",
    )
    parser.add_argument(
        "--part-b-inner-attack",
        type=str,
        default="ce",
        choices=["ce", "kl"],
        help="Part B inner PGD-10 attack objective (default: ce).",
    )
    parser.add_argument(
        "--part-b-unnormalized",
        action="store_true",
        help="Use unnormalized CE + beta*KL instead of normalized 1/(1+beta) + beta/(1+beta).",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Optional output folder override (defaults to --model).")
    parser.add_argument("--loss-w-min", type=float, default=0.5, help="Part C minimum adversarial BCE weight floor.")
    parser.add_argument("--loss-kl-lambda", type=float, default=8.0, help="Part C distortion-gated MART inconsistency weight.")
    parser.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP + channels_last on CUDA.")
    parser.add_argument("--force", action="store_true", help="Retrain even if final.pt already exists.")
    return parser.parse_args()


def main() -> None:
    """Configure defaults and run training for the requested model."""
    args = parse_args()

    save_name = args.run_name or args.model
    final_ckpt = os.path.join(args.output_dir, "checkpoints", save_name, "final.pt")
    if os.path.exists(final_ckpt) and not args.force:
        print(f"[{save_name}] Checkpoint already exists at {final_ckpt}. Skipping (use --force to retrain).")
        return

    # Auto-resolve canonical dependency paths if not explicitly passed.
    ref_ckpt = args.ref_ckpt
    if ref_ckpt is None:
        if args.model == "Soft-4":
            ref_ckpt = os.path.join(args.output_dir, "checkpoints", "AT-4", "best.pt")
        elif args.model == "Soft-8":
            ref_ckpt = os.path.join(args.output_dir, "checkpoints", "AT-8", "best.pt")
        elif args.model in {"Label-r", "Label-c"}:
            ref_ckpt = os.path.join(args.output_dir, "checkpoints", "AT-4", "best.pt")

    ssim_stats = args.ssim_stats
    if ssim_stats is None and args.model in {"Label-r", "Label-c", "Loss-r", "Loss-c"}:
        ssim_stats = os.path.join(args.output_dir, "ssim_stats.json")

    cfg = TrainConfig(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        device=args.device,
        soft_lambda=args.soft_lambda,
        soft_temp=args.soft_temp,
        label_beta=args.label_beta,
        part_b_mode=args.part_b_mode,
        part_b_normalized=not args.part_b_unnormalized,
        part_b_inner_attack=args.part_b_inner_attack,
        loss_w_min=args.loss_w_min,
        loss_kl_lambda=args.loss_kl_lambda,
        ref_checkpoint=ref_ckpt,
        ssim_stats_path=ssim_stats,
        use_constant_r=args.model in {"Label-c", "Loss-c"},
        use_amp=not args.no_amp,
        run_name=args.run_name,
    )
    train_model(cfg, verbose=True)


if __name__ == "__main__":
    main()
