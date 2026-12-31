# Graded Assignment 2: Mitigating Robust Overfitting with Soft Labels and Distortion-Aware Training

**Course:** EE 48012 / 58012 — Security, Privacy & Robustness in Machine Learning  
**Dataset:** CIFAR-10 (49,000 train / 1,000 stratified val / 10,000 test)  
**Model:** ResNet-18 with CIFAR-style stem (`3×3` stride-1 conv, no max-pooling, internal `[0, 1]` normalization)  
**Framework:** PyTorch (FP16 AMP + `channels_last`, optimized for Kaggle 2× T4 GPUs)  
**Report:** [`report/assignment2_report.pdf`](report/assignment2_report.pdf) ([LaTeX source](report/assignment2_report.tex))

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── report/
│   ├── assignment2_report.tex      # 6-page LaTeX report source
│   ├── assignment2_report.pdf      # Compiled 6-page PDF report
│   └── figures/                    # Final vector PDF figures included in the report
├── src/
│   ├── config.py                   # Common hyperparameters, budgets, seeds
│   ├── data.py                     # CIFAR-10 loaders (fast S3 mirror), 49k/1k split, 5k probe
│   ├── model.py                    # CIFAR-style ResNet-18 with internal [0, 1] normalization
│   ├── attacks.py                  # Pixel-space PGD-10/20 (CE & KL) and AutoAttack wrapper
│   ├── ssim.py                     # GPU Wang et al. (2004) SSIM, r(x, x'), c & r_bar calibration
│   ├── losses.py                   # Part A soft-label, Part B distortion-aware label, Part C MART loss
│   ├── trainer.py                  # Unified 40-epoch SGD+AMP loop, best/final checkpointing
│   ├── evaluator.py                # Clean/PGD-20, overfitting gap, 1k PGD-20 & AutoAttack, ref probe
│   └── plotting.py                 # All report figures (PNG/PDF) and tables (CSV/MD/LaTeX)
├── scripts/
│   ├── train.py                    # Train any single model
│   ├── compute_ssim_stats.py       # Calibrate fixed c (95th percentile) and r_bar against AT-8
│   ├── eval_model.py               # Evaluate best & final checkpoints on all metrics
│   ├── eval_part_a_refs.py         # Part A Task 3 reference probe (5,000 samples vs Soft-4)
│   ├── make_tables_and_figures.py  # Generate every figure and table
│   └── run_kaggle_2gpu.py          # Parallel 2x T4 GPU orchestrator (Part A / B / C / all)
├── notebooks/
│   └── assignment2_kaggle.ipynb    # Interactive Kaggle 2x T4 notebook with derivations & docstrings
└── tests/
    └── test_smoke.py               # Unit tests for architecture, PGD/SSIM bounds, simplex labels, grads
```

---

## Installation

```bash
pip install -r requirements.txt
```

On Kaggle (2× T4), only `autoattack` needs to be installed:

```bash
pip install -q git+https://github.com/fra31/auto-attack.git
```

Verify the installation with the unit/smoke test suite (no dataset download required):

```bash
python tests/test_smoke.py
```

---

## Method Summary

- **Common Setup (all models):** 40 epochs, SGD (`lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`, `batch_size=128`), LR divided by 10 after epochs 20 and 30; random-start PGD-10 ($\varepsilon=8/255$, step $2/255$; for `AT-4`, $\varepsilon=4/255$, step $1/255$). All attacks and SSIM calculations operate strictly in `[0, 1]` pixel space; CIFAR-10 normalization is applied inside `CIFARResNet18.forward()`.
- **Part A (`Soft-4`, `Soft-8`):** Hard-label CE PGD-10 inner maximization; outer minimization uses detached convex soft labels $\tilde{y}(x', y) = (1 - \lambda)e_y + \lambda p_{\text{ref}}(x')$ ($\lambda=0.6$) with fixed reference `AT-4` or `AT-8` (`best.pt`).
- **SSIM Calibration:** Over 5,000 unaugmented training images crafted against `AT-8` (`best.pt`), $c = 0.11082$ (95th percentile of $1 - \mathrm{SSIM}(x, x')$) and $\bar{r} = 0.5126$ (mean of $r(x, x')$).
- **Part B (`Label-r`, `Label-c`):** Hard-label CE PGD-10 inner maximization; normalized 1:6 TRADES-style outer objective $\frac{1}{7}\mathcal{L}_{\text{CE}}(f_\theta(x), e_y) + \frac{6}{7}D_{\text{KL}}(\mathrm{stopgrad}(q_r) \,\|\, p_\theta(x'))$ with ground-truth anchored distortion label $q_r(x, x', y) = 0.4\,e_y + 0.6\big((1 - r)p_{\text{ref}}(x) + r p_{\text{ref}}(x')\big)$ using `AT-4` (`best.pt`). `Label-c` replaces per-sample $r$ with constant $\bar{r}$.
- **Part C (`Loss-r`, `Loss-c`):** Hard-label, reference-free **Full Distortion-Aware MART** loss extending Wang et al. (2020): $w(r)\,\mathrm{BCE}(p_\theta(x'), y) + \lambda(1 - r)\,\mathrm{KL}(p_\theta(x) \| p_\theta(x'))\cdot(1 - p_\theta(x)_y)$ with $w(r) = w_{\min} + (1 - w_{\min})(1 - r)$ ($w_{\min}=0.5$, $\lambda=8.0$). `Loss-c` replaces $r$ with $\bar{r}$.

---

## Experimental Results Summary

### All Table 1 Models (CIFAR-10 Test Set & First 1,000 Test Images)

| Model | Best Ep | Best Clean (%) | Best PGD-20 (%) | Final Clean (%) | Final PGD-20 (%) | Gap (pp) | 1k PGD-20 (%) | 1k AutoAttack (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AT-8** | 38 | 81.28 | 49.75 | 81.67 | 49.56 | +0.19 | 48.5 | 45.6 |
| **AT-4** | 31 | 88.22 | 37.81 | 88.54 | 36.73 | +1.08 | 36.5 | 34.5 |
| **Soft-4** | 40 | 83.84 | 48.68 | 83.84 | 48.63 | +0.05 | 47.9 | 45.1 |
| **Soft-8** | 31 | 81.39 | 50.15 | 81.59 | 50.09 | +0.06 | 48.2 | 44.9 |
| **Label-r** | 34 | 84.41 | 48.41 | 84.53 | 48.06 | +0.35 | 48.4 | 45.4 |
| **Label-c** | 36 | **84.63** | 48.33 | **84.77** | 48.67 | -0.34 | 48.3 | **46.4** |
| **Loss-r** | 35 | 75.27 | 51.25 | 75.38 | 51.86 | **-0.61** | **52.0** | 45.8 |
| **Loss-c** | 38 | 75.57 | **52.30** | 76.05 | **51.97** | +0.33 | 51.3 | 45.2 |

### Part A Task 3 Reference Probe (5,000 Training Samples Crafted Against `Soft-4`)

| Reference | Clean $x$ Acc (%) | Clean $x$ Mean $p_{\mathrm{ref}}(y)$ | Adv $x'$ Acc (%) | Adv $x'$ Mean $p_{\mathrm{ref}}(y)$ |
| :--- | :---: | :---: | :---: | :---: |
| **Clean ($\varepsilon_{\mathrm{ref}} = 0$)** | 99.42 | 0.9847 | 72.66 | 0.7027 |
| **AT-4 ($\varepsilon_{\mathrm{ref}} = 4/255$)** | 95.26 | 0.8739 | 68.88 | 0.6173 |
| **AT-8 ($\varepsilon_{\mathrm{ref}} = 8/255$)** | 87.52 | 0.7097 | 67.24 | 0.5587 |

---

## Reproducing All Experiments

### Fast 2× GPU Parallel Orchestrator (Kaggle 2× T4)

```bash
# Part A: Train & evaluate Clean, AT-8, AT-4, Soft-4, Soft-8 + Task 3 probe + SSIM calibration
python -m scripts.run_kaggle_2gpu --stage partA --output-dir outputs

# Part B: Train & evaluate Label-r and Label-c in parallel (AT-4 ref, CE PGD-10, normalized 1:6 TRADES)
python -m scripts.run_kaggle_2gpu --stage partB --part-b-ref AT-4 --part-b-mode anchored --label-beta 6.0 --part-b-inner-attack ce --best-part-a Soft-4 --best-part-b Label-c --output-dir outputs

# Part C: Train & evaluate Loss-r and Loss-c in parallel + build all final tables & figures
python -m scripts.run_kaggle_2gpu --stage partC --best-part-a Soft-4 --best-part-b Label-c --output-dir outputs
```

### Single-GPU Commands for Every Model & Evaluation

```bash
# 1. Training
python -m scripts.train --model AT-8 --device cuda:0
python -m scripts.train --model AT-4 --device cuda:0
python -m scripts.train --model Clean --device cuda:0
python -m scripts.train --model Soft-4 --ref-ckpt outputs/checkpoints/AT-4/best.pt --soft-lambda 0.6 --device cuda:0
python -m scripts.train --model Soft-8 --ref-ckpt outputs/checkpoints/AT-8/best.pt --soft-lambda 0.6 --device cuda:0

# 2. Fixed SSIM calibration (computes c=0.11082 and r_bar=0.5126 on 5,000 train samples vs AT-8)
python -m scripts.compute_ssim_stats --at8-ckpt outputs/checkpoints/AT-8/best.pt --device cuda:0

# 3. Part B & Part C Training
python -m scripts.train --model Label-r --ref-ckpt outputs/checkpoints/AT-4/best.pt --ssim-stats outputs/ssim_stats.json --part-b-mode anchored --label-beta 6.0 --part-b-inner-attack ce --device cuda:0
python -m scripts.train --model Label-c --ref-ckpt outputs/checkpoints/AT-4/best.pt --ssim-stats outputs/ssim_stats.json --part-b-mode anchored --label-beta 6.0 --part-b-inner-attack ce --device cuda:0
python -m scripts.train --model Loss-r --ssim-stats outputs/ssim_stats.json --loss-w-min 0.5 --loss-kl-lambda 8.0 --device cuda:0
python -m scripts.train --model Loss-c --ssim-stats outputs/ssim_stats.json --loss-w-min 0.5 --loss-kl-lambda 8.0 --device cuda:0

# 4. Evaluation (Clean, PGD-20 best/final, Overfitting Gap, 1k PGD-20 & AutoAttack)
for m in AT-8 AT-4 Soft-4 Soft-8 Label-r Label-c Loss-r Loss-c; do
    python -m scripts.eval_model --model "$m" --device cuda:0
done

# 5. Part A Task 3 Reference Probe (5,000 train images crafted against Soft-4)
python -m scripts.eval_part_a_refs --device cuda:0
```

---

## Exact Command for Every Figure and Table in the Report

| Report Artifact | Output File(s) | Exact Command |
| :--- | :--- | :--- |
| **Figure 1 — AT-8 Train vs. Val PGD-10 Overfitting Curve** | `outputs/figures/fig_part_a_at8_overfitting.{png,pdf}` | `python -m scripts.make_tables_and_figures --part A --output-dir outputs` |
| **Table 1 — Part A Model Comparison (`AT-8`, `AT-4`, `Soft-4`, `Soft-8`)** | `outputs/tables/table_part_a.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part A --output-dir outputs` |
| **Table 2 — Part A Task 3 Reference Probe (5,000 samples)** | `outputs/tables/table_part_a_ref_probe.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part A --output-dir outputs` |
| **Figure 2 — Histogram of SSIM Distortion $r(x, x')$** | `outputs/figures/fig_part_b_r_histogram.{png,pdf}` | `python -m scripts.make_tables_and_figures --part B --best-part-a Soft-4 --output-dir outputs` |
| **Figure 3 — 3 Smallest & 3 Largest $1 - \mathrm{SSIM}(x, x')$ Pairs** | `outputs/figures/fig_part_b_extremes.{png,pdf}` | `python -m scripts.make_tables_and_figures --part B --best-part-a Soft-4 --output-dir outputs` |
| **Table 3 — Part B Comparison (`AT-8`, `Soft-4`, `Label-r`, `Label-c`)** | `outputs/tables/table_part_b.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part B --best-part-a Soft-4 --output-dir outputs` |
| **Table 4 — Part C Master Table (`AT-8`, `Soft-4`, `Label-c`, `Loss-r`, `Loss-c`)** | `outputs/tables/table_part_c.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part C --best-part-a Soft-4 --best-part-b Label-c --output-dir outputs` |
| **Figure 4 — Validation PGD-10 Accuracy Across Epochs (Part C Models)** | `outputs/figures/fig_part_c_val_curves.{png,pdf}` | `python -m scripts.make_tables_and_figures --part C --best-part-a Soft-4 --best-part-b Label-c --output-dir outputs` |
| **Table 5 — All Table 1 Models Summary** | `outputs/tables/table_all_models.{md,csv,tex}` | `python -m scripts.make_tables_and_figures --part all --best-part-a Soft-4 --best-part-b Label-c --output-dir outputs` |
