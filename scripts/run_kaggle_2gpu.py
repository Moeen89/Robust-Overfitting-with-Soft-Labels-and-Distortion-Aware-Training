"""Parallel 2x T4 GPU orchestrator for Kaggle and multi-GPU workstations.

Instead of splitting a small 128-image CIFAR-10 mini-batch across 2 GPUs with
``DataParallel`` (which adds synchronization overhead and alters BatchNorm
statistics), this orchestrator runs **independent models and evaluations in
parallel across ``cuda:0`` and ``cuda:1``**, giving a clean ~2x speedup with
exact single-GPU BatchNorm behavior.

Stages:
    - ``partA``: Trains Clean, AT-8, AT-4 -> Soft-4, Soft-8 -> evaluates all
      Part A models, runs the 5,000-sample reference probe, computes SSIM
      ``c`` & ``r_bar``, and generates Part A tables & figures.
    - ``partB``: Trains Label-r & Label-c in parallel using ``--part-b-ref``
      (default ``AT-4``), evaluates them, and generates Part B tables & figures.
    - ``partC``: Trains Loss-r & Loss-c in parallel, evaluates them, and
      generates Part C & master tables/figures.
    - ``all``: Runs ``partA`` -> ``partB`` -> ``partC`` end-to-end.

Example:
    python -m scripts.run_kaggle_2gpu --stage partA --output-dir /kaggle/working/outputs
    python -m scripts.run_kaggle_2gpu --stage all --part-b-ref AT-4 --output-dir /kaggle/working/outputs
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import List, Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def run_parallel_commands(jobs: List[Tuple[str, List[str]]], log_dir: str) -> None:
    """Launch up to 2 shell commands concurrently (one per GPU) and wait.

    If only 1 GPU (or CPU) is available, runs the jobs sequentially and remaps
    any ``cuda:1`` flag to ``cuda:0``.

    Args:
        jobs: List of ``(job_name, argv_list)`` tuples.
        log_dir: Directory where per-job stdout/stderr logs are written.

    Raises:
        RuntimeError: If any subprocess exits with a non-zero return code.
    """
    os.makedirs(log_dir, exist_ok=True)
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if num_gpus < 2:
        for name, cmd in jobs:
            mapped_cmd = ["cuda:0" if tok == "cuda:1" else tok for tok in cmd]
            print(f"\n>>> [Sequential] Running {name}: {' '.join(mapped_cmd)}")
            res = subprocess.run(mapped_cmd, cwd=REPO_ROOT)
            if res.returncode != 0:
                raise RuntimeError(f"Job {name} failed with exit code {res.returncode}.")
        return

    # 2+ GPUs available: launch jobs in parallel, teeing prefixed output live
    # to stdout (so Kaggle shows real-time epoch progress) and to per-job logs.
    print_lock = threading.Lock()
    procs = []
    threads = []
    start = time.time()

    def _stream_output(job_name: str, pipe, log_fh) -> None:
        for line in iter(pipe.readline, ""):
            log_fh.write(line)
            log_fh.flush()
            with print_lock:
                print(f"[{job_name}] {line}", end="", flush=True)
        pipe.close()

    for name, cmd in jobs:
        log_path = os.path.join(log_dir, f"{name}.log")
        print(f">>> [2x GPU Parallel] Launching {name} (log: {log_path})", flush=True)
        log_file = open(log_path, "w", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        p = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        t = threading.Thread(target=_stream_output, args=(name, p.stdout, log_file), daemon=True)
        t.start()
        procs.append((name, p, log_file, log_path))
        threads.append(t)

    failed = []
    for (name, p, log_file, log_path), t in zip(procs, threads):
        rc = p.wait()
        t.join()
        log_file.close()
        elapsed = (time.time() - start) / 60.0
        print(f"<<< [Finished] {name} | exit={rc} | elapsed={elapsed:.1f} min", flush=True)
        if rc != 0:
            failed.append((name, rc, log_path))

    if failed:
        for name, rc, log_path in failed:
            print(f"\n--- Last 30 lines of failed job {name} ({log_path}) ---")
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = f.readlines()[-30:]
            print("".join(tail))
        raise RuntimeError(f"Parallel stage failed for jobs: {[x[0] for x in failed]}")


def _train_cmd(model: str, device: str, args: argparse.Namespace, extra: List[str] | None = None) -> List[str]:
    """Build subprocess argv list to train ``model`` on ``device``."""
    cmd = [
        sys.executable, "-m", "scripts.train",
        "--model", model,
        "--device", device,
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
        "--epochs", str(args.epochs),
        "--seed", str(args.seed),
        "--num-workers", str(args.num_workers),
    ]
    if extra:
        cmd.extend(extra)
    return cmd


def _eval_cmd(model: str, device: str, args: argparse.Namespace) -> List[str]:
    """Build subprocess argv list to evaluate ``model`` on ``device``."""
    cmd = [
        sys.executable, "-m", "scripts.eval_model",
        "--model", model,
        "--device", device,
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
        "--seed", str(args.seed),
        "--num-workers", str(args.num_workers),
    ]
    if args.skip_autoattack:
        cmd.append("--skip-autoattack")
    return cmd


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Kaggle 2-GPU orchestrator."""
    parser = argparse.ArgumentParser(
        description="Run Assignment 2 stages efficiently across 2x T4 GPUs."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["partA", "partB_compare", "partB", "partC", "all"],
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--part-b-ref",
        type=str,
        default="AT-4",
        choices=["AT-4", "AT-8"],
        help="Reference model chosen from Part A for Label-r and Label-c.",
    )
    parser.add_argument(
        "--part-b-mode",
        type=str,
        default="anchored",
        choices=["anchored", "two_way", "three_way", "derivative_gated"],
        help="Part B soft-label formulation to promote/train for canonical Label-r and Label-c.",
    )
    parser.add_argument("--label-beta", type=float, default=6.0, help="Part B normalized TRADES beta (default 6.0 -> 1/7 clean, 6/7 robust).")
    parser.add_argument(
        "--part-b-inner-attack",
        type=str,
        default="ce",
        choices=["ce", "kl"],
        help="Part B inner PGD-10 objective (default: ce).",
    )
    parser.add_argument("--best-part-a", type=str, default="Soft-4", choices=["Soft-4", "Soft-8"])
    parser.add_argument("--best-part-b", type=str, default="Label-c", choices=["Label-r", "Label-c"])
    parser.add_argument("--skip-autoattack", action="store_true")
    return parser.parse_args()


def _config_matches_part_b(
    hist_path: str,
    mode: str,
    beta: float,
    inner_attack: str = "ce",
    normalized: bool = True,
) -> bool:
    """Return True only if an existing Part B checkpoint matches mode, beta, attack, and normalization."""
    if not os.path.exists(hist_path):
        return False
    with open(hist_path, "r", encoding="utf-8") as f:
        cfg = json.load(f).get("config", {})
    return (
        cfg.get("part_b_mode") == mode
        and abs(float(cfg.get("label_beta", -1.0)) - float(beta)) < 1e-6
        and cfg.get("part_b_normalized") is normalized
        and cfg.get("part_b_inner_attack") == inner_attack
    )


def _promote_variant_to_label_r(
    output_dir: str,
    mode: str,
    beta: float,
    inner_attack: str = "ce",
) -> bool:
    """Copy a matching ``Label-r-<mode>`` run into canonical ``Label-r``.

    Verifies that the saved variant matches ``mode``, ``beta``, ``inner_attack``,
    and normalized TRADES so older runs are never promoted by mistake.
    """
    src_name = f"Label-r-{mode}"
    src_ckpt_dir = os.path.join(output_dir, "checkpoints", src_name)
    dst_ckpt_dir = os.path.join(output_dir, "checkpoints", "Label-r")
    if not os.path.exists(os.path.join(src_ckpt_dir, "final.pt")):
        return False
    if not _config_matches_part_b(
        os.path.join(src_ckpt_dir, "history.json"), mode, beta, inner_attack=inner_attack, normalized=True
    ):
        print(
            f">>> Ignoring older {src_name} checkpoint (config does not match "
            f"normalized TRADES mode={mode!r}, beta={beta}, inner={inner_attack!r}); training fresh Label-r."
        )
        return False

    os.makedirs(dst_ckpt_dir, exist_ok=True)
    for fname in ("best.pt", "final.pt", "history.json"):
        s = os.path.join(src_ckpt_dir, fname)
        d = os.path.join(dst_ckpt_dir, fname)
        if os.path.exists(s):
            shutil.copy2(s, d)

    src_metrics = os.path.join(output_dir, "metrics", f"{src_name}.json")
    dst_metrics = os.path.join(output_dir, "metrics", "Label-r.json")
    if os.path.exists(src_metrics):
        with open(src_metrics, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["model_name"] = "Label-r"
        m["source_variant"] = src_name
        with open(dst_metrics, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
    print(f">>> Promoted {src_name} -> canonical Label-r (no retraining needed).")
    return True


def main() -> None:
    """Execute the requested experimental stage(s)."""
    args = parse_args()
    log_dir = os.path.join(args.output_dir, "logs")

    # Pre-download CIFAR-10 once via fast S3 mirrors before launching parallel workers.
    print(">>> Pre-fetching CIFAR-10 dataset via fast S3 mirrors (avoids parallel download races)...")
    from src.data import ensure_cifar10_downloaded
    ensure_cifar10_downloaded(args.data_dir)

    if args.stage in {"partA", "all"}:
        # Step A1: Train AT-8 (GPU 0) and AT-4 (GPU 1) in parallel, then Clean (~2 min).
        run_parallel_commands(
            [
                ("train_AT-8", _train_cmd("AT-8", "cuda:0", args)),
                ("train_AT-4", _train_cmd("AT-4", "cuda:1", args)),
            ],
            log_dir,
        )
        run_parallel_commands([("train_Clean", _train_cmd("Clean", "cuda:0", args))], log_dir)

        # Step A2: Train Soft-4 (GPU 0) and Soft-8 (GPU 1) in parallel.
        run_parallel_commands(
            [
                ("train_Soft-4", _train_cmd("Soft-4", "cuda:0", args)),
                ("train_Soft-8", _train_cmd("Soft-8", "cuda:1", args)),
            ],
            log_dir,
        )

        # Step A3: Evaluate AT-8, AT-4, Soft-4, Soft-8 in parallel pairs.
        run_parallel_commands(
            [
                ("eval_AT-8", _eval_cmd("AT-8", "cuda:0", args)),
                ("eval_AT-4", _eval_cmd("AT-4", "cuda:1", args)),
            ],
            log_dir,
        )
        run_parallel_commands(
            [
                ("eval_Soft-4", _eval_cmd("Soft-4", "cuda:0", args)),
                ("eval_Soft-8", _eval_cmd("Soft-8", "cuda:1", args)),
            ],
            log_dir,
        )

        # Step A4: Part A Task 3 reference probe (GPU 0) + SSIM calibration for Part B/C (GPU 1).
        run_parallel_commands(
            [
                (
                    "eval_part_a_refs",
                    [
                        sys.executable, "-m", "scripts.eval_part_a_refs",
                        "--device", "cuda:0",
                        "--data-dir", args.data_dir,
                        "--output-dir", args.output_dir,
                        "--seed", str(args.seed),
                    ],
                ),
                (
                    "compute_ssim_stats",
                    [
                        sys.executable, "-m", "scripts.compute_ssim_stats",
                        "--device", "cuda:1",
                        "--data-dir", args.data_dir,
                        "--output-dir", args.output_dir,
                        "--seed", str(args.seed),
                    ],
                ),
            ],
            log_dir,
        )

        # Generate Part A outputs.
        subprocess.run(
            [
                sys.executable, "-m", "scripts.make_tables_and_figures",
                "--part", "A",
                "--output-dir", args.output_dir,
            ],
            cwd=REPO_ROOT,
            check=True,
        )

    if args.stage == "partB_compare":
        ref_ckpt = os.path.join(args.output_dir, "checkpoints", args.part_b_ref, "best.pt")
        ssim_stats = os.path.join(args.output_dir, "ssim_stats.json")
        if not os.path.exists(ssim_stats):
            run_parallel_commands(
                [
                    (
                        "compute_ssim_stats",
                        [
                            sys.executable, "-m", "scripts.compute_ssim_stats",
                            "--device", "cuda:0",
                            "--data-dir", args.data_dir,
                            "--output-dir", args.output_dir,
                            "--seed", str(args.seed),
                        ],
                    )
                ],
                log_dir,
            )

        # Round 1: Train two_way (GPU 0) and three_way (GPU 1) in parallel.
        run_parallel_commands(
            [
                (
                    "train_Label-r-two_way",
                    _train_cmd(
                        "Label-r", "cuda:0", args,
                        ["--ref-ckpt", ref_ckpt, "--ssim-stats", ssim_stats,
                         "--part-b-mode", "two_way", "--run-name", "Label-r-two_way"],
                    ),
                ),
                (
                    "train_Label-r-three_way",
                    _train_cmd(
                        "Label-r", "cuda:1", args,
                        ["--ref-ckpt", ref_ckpt, "--ssim-stats", ssim_stats,
                         "--part-b-mode", "three_way", "--run-name", "Label-r-three_way"],
                    ),
                ),
            ],
            log_dir,
        )

        # Round 2: Train derivative_gated (GPU 0) while evaluating two_way (GPU 1).
        run_parallel_commands(
            [
                (
                    "train_Label-r-derivative_gated",
                    _train_cmd(
                        "Label-r", "cuda:0", args,
                        ["--ref-ckpt", ref_ckpt, "--ssim-stats", ssim_stats,
                         "--part-b-mode", "derivative_gated", "--run-name", "Label-r-derivative_gated"],
                    ),
                ),
                ("eval_Label-r-two_way", _eval_cmd("Label-r-two_way", "cuda:1", args)),
            ],
            log_dir,
        )

        # Round 3: Evaluate three_way (GPU 0) and derivative_gated (GPU 1) in parallel.
        run_parallel_commands(
            [
                ("eval_Label-r-three_way", _eval_cmd("Label-r-three_way", "cuda:0", args)),
                ("eval_Label-r-derivative_gated", _eval_cmd("Label-r-derivative_gated", "cuda:1", args)),
            ],
            log_dir,
        )

        # Save side-by-side comparison table for all 3 Part B candidates.
        from src.plotting import build_metrics_table
        tab_dir = os.path.join(args.output_dir, "tables")
        df_cmp = build_metrics_table(
            args.output_dir,
            ["AT-8", args.best_part_a, "Label-r-two_way", "Label-r-three_way", "Label-r-derivative_gated"],
            save_prefix=os.path.join(tab_dir, "table_part_b_variants"),
        )
        print("\n=== Part B Variant Comparison (choose winner for --part-b-mode) ===")
        print(df_cmp.to_string(index=False))

    if args.stage in {"partB", "all"}:
        ref_ckpt = os.path.join(args.output_dir, "checkpoints", args.part_b_ref, "best.pt")
        ssim_stats = os.path.join(args.output_dir, "ssim_stats.json")
        if not os.path.exists(ssim_stats):
            run_parallel_commands(
                [
                    (
                        "compute_ssim_stats",
                        [
                            sys.executable, "-m", "scripts.compute_ssim_stats",
                            "--device", "cuda:0",
                            "--data-dir", args.data_dir,
                            "--output-dir", args.output_dir,
                            "--seed", str(args.seed),
                        ],
                    )
                ],
                log_dir,
            )

        promoted = _promote_variant_to_label_r(
            args.output_dir, args.part_b_mode, args.label_beta, inner_attack=args.part_b_inner_attack
        )
        mode_flags = [
            "--ref-ckpt", ref_ckpt,
            "--ssim-stats", ssim_stats,
            "--part-b-mode", args.part_b_mode,
            "--label-beta", str(args.label_beta),
            "--part-b-inner-attack", args.part_b_inner_attack,
        ]

        # Retrain canonical Label-r / Label-c if an existing run came from a different config.
        label_r_hist = os.path.join(args.output_dir, "checkpoints", "Label-r", "history.json")
        force_label_r = os.path.exists(label_r_hist) and not _config_matches_part_b(
            label_r_hist, args.part_b_mode, args.label_beta,
            inner_attack=args.part_b_inner_attack, normalized=True
        )
        label_c_hist = os.path.join(args.output_dir, "checkpoints", "Label-c", "history.json")
        force_label_c = os.path.exists(label_c_hist) and not _config_matches_part_b(
            label_c_hist, args.part_b_mode, args.label_beta,
            inner_attack=args.part_b_inner_attack, normalized=True
        )

        label_r_flags = mode_flags + (["--force"] if force_label_r else [])
        label_c_flags = mode_flags + (["--force"] if force_label_c else [])
        eval_r_cmd = _eval_cmd("Label-r", "cuda:0", args) + (["--force"] if force_label_r else [])
        eval_c_cmd = _eval_cmd("Label-c", "cuda:1", args) + (["--force"] if force_label_c else [])

        if promoted:
            run_parallel_commands(
                [("train_Label-c", _train_cmd("Label-c", "cuda:0", args, label_c_flags))],
                log_dir,
            )
            run_parallel_commands(
                [("eval_Label-c", eval_c_cmd)],
                log_dir,
            )
        else:
            run_parallel_commands(
                [
                    ("train_Label-r", _train_cmd("Label-r", "cuda:0", args, label_r_flags)),
                    ("train_Label-c", _train_cmd("Label-c", "cuda:1", args, label_c_flags)),
                ],
                log_dir,
            )
            run_parallel_commands(
                [
                    ("eval_Label-r", eval_r_cmd),
                    ("eval_Label-c", eval_c_cmd),
                ],
                log_dir,
            )
        # Regenerate all tables & figures (updates Part B, Part C summary curve, and All-Model table).
        subprocess.run(
            [
                sys.executable, "-m", "scripts.make_tables_and_figures",
                "--part", "all",
                "--output-dir", args.output_dir,
                "--best-part-a", args.best_part_a,
                "--best-part-b", args.best_part_b,
            ],
            cwd=REPO_ROOT,
            check=True,
        )

    if args.stage in {"partC", "all"}:
        ssim_stats = os.path.join(args.output_dir, "ssim_stats.json")
        run_parallel_commands(
            [
                ("train_Loss-r", _train_cmd("Loss-r", "cuda:0", args, ["--ssim-stats", ssim_stats])),
                ("train_Loss-c", _train_cmd("Loss-c", "cuda:1", args, ["--ssim-stats", ssim_stats])),
            ],
            log_dir,
        )
        run_parallel_commands(
            [
                ("eval_Loss-r", _eval_cmd("Loss-r", "cuda:0", args)),
                ("eval_Loss-c", _eval_cmd("Loss-c", "cuda:1", args)),
            ],
            log_dir,
        )
        subprocess.run(
            [
                sys.executable, "-m", "scripts.make_tables_and_figures",
                "--part", "all",
                "--output-dir", args.output_dir,
                "--best-part-a", args.best_part_a,
                "--best-part-b", args.best_part_b,
            ],
            cwd=REPO_ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
