# Graded Assignment 2: Mitigating Robust Overfitting with Soft Labels and Distortion-Aware Training

**Course:** EE 48012 / 58012 — Security, Privacy & Robustness in Machine Learning  
**Dataset:** CIFAR-10 (49,000 train / 1,000 stratified val / 10,000 test)  
**Model:** ResNet-18 with CIFAR-style stem (`3×3` stride-1 conv, no max-pooling, internal `[0, 1]` normalization)  
**Framework:** PyTorch (optimized for Kaggle 2× T4 GPUs)

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── config.py          # Common hyperparameters, budgets, seeds
│   ├── data.py            # CIFAR-10 loaders, 49k/1k stratified split, 5k probe subset
│   ├── model.py           # CIFAR-style ResNet-18 with internal [0, 1] normalization
│   ├── attacks.py         # Pixel-space PGD-10/20 (CE & TRADES-KL) and AutoAttack wrapper
│   ├── ssim.py            # GPU Wang et al. (2004) SSIM, distortion r(x, x'), c & r_bar calibration
│   ├── losses.py          # Part A soft-label, Part B distortion-aware label, Part C distortion-aware loss
│   ├── trainer.py         # Unified 40-epoch SGD loop, best/final checkpointing, history logging
│   ├── evaluator.py       # Clean/PGD-20, overfitting gap, first-1k PGD-20 & AutoAttack, Part A probe
│   └── plotting.py        # All report figures (PNG/PDF) and tables (CSV/Markdown/LaTeX)
├── scripts/
│   ├── train.py                  # Train any single model
│   ├── compute_ssim_stats.py     # Compute fixed c (95th percentile) and r_bar against AT-8
│   ├── eval_model.py             # Evaluate any single model on all metrics
│   ├── eval_part_a_refs.py       # Part A Task 3 reference probe (5,000 samples vs Soft-4)
│   ├── make_tables_and_figures.py# Generate every figure and table
│   └── run_kaggle_2gpu.py        # Parallel 2x T4 GPU orchestrator (Part A / B / C / all)
├── notebooks/
│   └── assignment2_kaggle.ipynb  # Complete Kaggle 2x T4 notebook with math derivations & docstrings
└── tests/
    └── test_smoke.py             # Unit tests for shapes, simplex validity, PGD/SSIM bounds, gradients
```

---

## Installation

```bash
pip install -r requirements.txt
```

On Kaggle (2× T4), PyTorch, torchvision, numpy, pandas, and matplotlib are pre-installed; only `autoattack` needs to be installed:

```bash
pip install -q git+https://github.com/fra31/auto-attack.git
```

---

## Method Summary

- **Common Setup (all models):** 40 epochs, SGD (`lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`, `batch_size=128`), LR divided by 10 after epochs 20 and 30. All attacks and SSIM calculations operate strictly in `[0, 1]` pixel space; CIFAR-10 normalization is applied inside `CIFARResNet18.forward()`.
- **Part A (`Soft-4`, `Soft-8`):** Hard-label PGD-10 inner maximization (`eps=8/255, step=2/255`); outer minimization uses detached convex soft labels $\tilde{y}(x', y) = (1 - \lambda)e_y + \lambda p_{\text{ref}}(x')$ ($\lambda=0.6$) with fixed reference `AT-4` or `AT-8` (best checkpoint).
- **Part B (`Label-r`, `Label-c`):** Normalized TRADES-style objective $\frac{1}{1+\beta}\mathcal{L}_{\text{CE}}(f_\theta(x), e_y) + \frac{\beta}{1+\beta}D_{\text{KL}}(q_r \| p_\theta(x'))$ ($\beta=6.0$, i.e. $1/7$ clean + $6/7$ robust) with hard-label CE PGD-10 inner maximization and selectable distortion-aware label formulations (`--part-b-mode`):
  1. `anchored` *(default)*: $q_r(x, x', y) = (1 - \lambda)e_y + \lambda\big((1 - r)p_{\text{ref}}(x) + r p_{\text{ref}}(x')\big)$ ($\lambda = 0.6$)
  2. `two_way`: $q_r(x, x') = (1 - r)p_{\text{ref}}(x) + r p_{\text{ref}}(x')$
  3. `three_way`: $q_r(x, x', y) = (1 - r)\big((1-\lambda)e_y + \lambda p_{\text{ref}}(x)\big) + r p_{\text{ref}}(x')$
  4. `derivative_gated`: same 3-way form with Lipschitz-gated $\tilde{r} = r \exp(-\delta_2 / (r + \epsilon))$, where $\delta_2 = \frac{1}{2}\|p_{\text{ref}}(x) - p_{\text{ref}}(x')\|_1$.
  `Label-c` replaces per-sample $r(x, x')$ with constant $\bar{r}$.
- **Part C (`Loss-r`, `Loss-c`):** Hard-label, reference-free, **Full Distortion-Aware MART** loss extending Wang et al. (2020): $w(r)\,\mathrm{BCE}(p_\theta(x'), y) + \lambda(1 - r)\,\mathrm{KL}(p_\theta(x) \| p_\theta(x'))\cdot(1 - p_\theta(x)_y)$ with positive BCE floor $w(r) = w_{\min} + (1 - w_{\min})(1 - r)$ ($w_{\min}=0.5$, $\lambda=8.0$). `Loss-c` replaces $r$ with $\bar{r}$.

---

## Quick Run on Kaggle 2× T4 GPUs

Run all stages in parallel across `cuda:0` and `cuda:1` (~2–2.5 hours total):

```bash
# Step 1: Run Part A (trains Clean, AT-8, AT-4, Soft-4, Soft-8, evaluates all, computes SSIM stats)
python -m scripts.run_kaggle_2gpu --stage partA --output-dir outputs

# Step 2a (Optional): Compare all 3 Part B Label-r candidates (two_way, three_way, derivative_gated)
python -m scripts.run_kaggle_2gpu --stage partB_compare --part-b-ref AT-4 --best-part-a Soft-4 --output-dir outputs

# Step 2b: Train winning Part B mode (Label-r & Label-c in parallel, CE PGD-10 + normalized 1:6 TRADES)
python -m scripts.run_kaggle_2gpu --stage partB --part-b-ref AT-4 --part-b-mode anchored --label-beta 6.0 --part-b-inner-attack ce --best-part-a Soft-4 --output-dir outputs

# Step 3: Run Part C and build all final tables & figures
python -m scripts.run_kaggle_2gpu --stage partC --best-part-a Soft-4 --best-part-b Label-r --output-dir outputs
```

Or run everything in one command:

```bash
python -m scripts.run_kaggle_2gpu --stage all --part-b-ref AT-4 --best-part-a Soft-4 --best-part-b Label-r --output-dir outputs
```

---

## Exact Commands for Every Model, Table, and Figure

### 1. Training All Models

```bash
# Part A: Baseline & References
python -m scripts.train --model AT-8 --device cuda:0
python -m scripts.train --model AT-4 --device cuda:0
python -m scripts.train --model Clean --device cuda:0

# Part A: Soft-Label Models
python -m scripts.train --model Soft-4 --ref-ckpt outputs/checkpoints/AT-4/best.pt --device cuda:0
python -m scripts.train --model Soft-8 --ref-ckpt outputs/checkpoints/AT-8/best.pt --device cuda:0

# SSIM Calibration (computes fixed c and r_bar on 5,000 train images against AT-8)
python -m scripts.compute_ssim_stats --at8-ckpt outputs/checkpoints/AT-8/best.pt --device cuda:0

# Part B: Distortion-Aware Labels & Constant Control (replace AT-4 if Part A chose AT-8)
python -m scripts.train --model Label-r --ref-ckpt outputs/checkpoints/AT-4/best.pt --ssim-stats outputs/ssim_stats.json --device cuda:0
python -m scripts.train --model Label-c --ref-ckpt outputs/checkpoints/AT-4/best.pt --ssim-stats outputs/ssim_stats.json --device cuda:0

# Part C: Distortion-Aware Loss & Constant Control
python -m scripts.train --model Loss-r --ssim-stats outputs/ssim_stats.json --device cuda:0
python -m scripts.train --model Loss-c --ssim-stats outputs/ssim_stats.json --device cuda:0
```

### 2. Evaluation Commands

```bash
# Full metrics (Best & Final Clean/PGD-20, Overfitting Gap, First-1k PGD-20 & AutoAttack)
for m in AT-8 AT-4 Soft-4 Soft-8 Label-r Label-c Loss-r Loss-c; do
    python -m scripts.eval_model --model "$m" --device cuda:0
done

# Part A Task 3: Reference Probe (5,000 train images crafted against Soft-4)
python -m scripts.eval_part_a_refs --device cuda:0
```

### 3. Commands for Every Figure and Table

| Report Artifact | Output File(s) | Command |
| :--- | :--- | :--- |
| **Part A — AT-8 Overfitting Curve** | `outputs/figures/fig_part_a_at8_overfitting.{png,pdf}` | `python -m scripts.make_tables_and_figures --part A` |
| **Part A — Model Comparison Table** | `outputs/tables/table_part_a.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part A` |
| **Part A — Task 3 Reference Probe Table** | `outputs/tables/table_part_a_ref_probe.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part A` |
| **Part B — Histogram of $r(x, x')$** | `outputs/figures/fig_part_b_r_histogram.{png,pdf}` | `python -m scripts.make_tables_and_figures --part B --best-part-a Soft-4` |
| **Part B — 3 Smallest & 3 Largest $1 - \mathrm{SSIM}$ Grid** | `outputs/figures/fig_part_b_extremes.{png,pdf}` | `python -m scripts.make_tables_and_figures --part B --best-part-a Soft-4` |
| **Part B — Comparison Table** | `outputs/tables/table_part_b.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part B --best-part-a Soft-4` |
| **Part C — Master Comparison Table** | `outputs/tables/table_part_c.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part C --best-part-a Soft-4 --best-part-b Label-r` |
| **Part C — Validation PGD-10 Curves** | `outputs/figures/fig_part_c_val_curves.{png,pdf}` | `python -m scripts.make_tables_and_figures --part C --best-part-a Soft-4 --best-part-b Label-r` |
| **All Table 1 Models Summary** | `outputs/tables/table_all_models.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part all --best-part-a Soft-4 --best-part-b Label-r` |

---

## Verification Tests

Run the fast unit/smoke test suite (CPU or GPU, no dataset download required):

```bash
python tests/test_smoke.py
```
