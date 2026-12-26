"""CLI script to calibrate fixed SSIM constants ``c`` and ``r_bar``.

Crafts PGD-10 adversarial samples against ``AT-8`` on 5,000 unaugmented
training images, computes ``c`` as the 95th percentile of ``1 - SSIM(x, x')``,
computes ``r_bar`` as the mean of ``r(x, x')``, and saves both ``ssim_stats.json``
and ``ssim_probe_samples.npz`` (including the 3 smallest and 3 largest
``1 - SSIM`` image pairs for Part B visualization).

Example:
    python -m scripts.compute_ssim_stats --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import EPS_8, STEP_2, seed_everything
from src.data import get_train_probe_loader
from src.model import load_checkpoint_model
from src.ssim import calibrate_ssim_stats


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for SSIM calibration."""
    parser = argparse.ArgumentParser(
        description="Compute fixed SSIM calibration constants c and r_bar against AT-8."
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--at8-ckpt", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """Run SSIM calibration and print summary statistics."""
    args = parse_args()
    seed_everything(args.seed)

    at8_ckpt = args.at8_ckpt or os.path.join(args.output_dir, "checkpoints", "AT-8", "best.pt")
    at8_model = load_checkpoint_model(at8_ckpt, device=args.device, eval_mode=True)
    probe_loader = get_train_probe_loader(
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        download=True,
    )
    stats = calibrate_ssim_stats(
        at8_model=at8_model,
        probe_loader=probe_loader,
        output_dir=args.output_dir,
        eps=EPS_8,
        step_size=STEP_2,
        num_steps=10,
        device=args.device,
    )
    print("SSIM calibration complete:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
