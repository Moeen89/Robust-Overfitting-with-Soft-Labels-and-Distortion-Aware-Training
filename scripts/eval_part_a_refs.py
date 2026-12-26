"""CLI script for Part A Task 3 reference diagnostic on 5,000 training images.

Crafts PGD-10 adversarial samples ``x'`` against ``Soft-4`` on 5,000 training
images, then evaluates ``Clean`` (``eps_ref=0``, final checkpoint), ``AT-4``
(best checkpoint), and ``AT-8`` (best checkpoint) on the exact same ``x`` and
``x'``, reporting accuracy and mean true-class probability.

Example:
    python -m scripts.eval_part_a_refs --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import seed_everything
from src.evaluator import evaluate_part_a_references


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Part A Task 3 reference probe."""
    parser = argparse.ArgumentParser(
        description="Evaluate Clean, AT-4, and AT-8 references on 5,000 x and x' crafted against Soft-4."
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--soft4-ckpt", type=str, default=None)
    parser.add_argument("--clean-ckpt", type=str, default=None)
    parser.add_argument("--at4-ckpt", type=str, default=None)
    parser.add_argument("--at8-ckpt", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """Run the 5,000-image reference probe and save results."""
    args = parse_args()
    seed_everything(args.seed)

    ckpt_root = os.path.join(args.output_dir, "checkpoints")
    soft4_ckpt = args.soft4_ckpt or os.path.join(ckpt_root, "Soft-4", "best.pt")
    clean_ckpt = args.clean_ckpt or os.path.join(ckpt_root, "Clean", "final.pt")
    at4_ckpt = args.at4_ckpt or os.path.join(ckpt_root, "AT-4", "best.pt")
    at8_ckpt = args.at8_ckpt or os.path.join(ckpt_root, "AT-8", "best.pt")

    evaluate_part_a_references(
        soft4_ckpt=soft4_ckpt,
        clean_ckpt=clean_ckpt,
        at4_ckpt=at4_ckpt,
        at8_ckpt=at8_ckpt,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
