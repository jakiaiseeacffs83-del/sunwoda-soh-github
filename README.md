# LMM-PatchTSSA-Battery-SOH

This repository is a minimal runnable release for `LMM-PatchTSSA` for battery SOH prediction on the open-source TBSI-Sunwoda dataset. It keeps runnable code for the core PatchTST-family models and released result files for the additional baselines used in the paper figures.

## Repository Layout

```text
LMM-PatchTSSA-Battery-SOH/
  data/          # put the open-source Sunwoda dataset here
  layers/        # backbone layers required by the selected models
  models/        # PatchTST / PatchTSSA / LMM_PatchTST / LMM_PatchTSSA
  released_results/  # released CSV results for additional baselines in paper figures
  results/       # checkpoints, CSV outputs, and PDF figures
  utils/         # minimal utility dependency
  plot_results.py
  run.py
  requirements.txt
```

## Environment

```bash
pip install -r requirements.txt
```

## Datasets & Data Availability

### Pre-included TBSI-Sunwoda Dataset
The open-source **TBSI-Sunwoda dataset** (`Features.xlsx` and `Labels.xlsx`) requested by the reviewer has been **directly pre-included** in this repository under:

```text
data/TBSI-Sunwoda-Battery-Dataset-main/TBSI-Sunwoda-Battery-Dataset-main/
  Features.xlsx
  Labels.xlsx
```

You can directly execute `python run.py --test-sheet B1T25` without any manual dataset downloading or placement. 

* Original Dataset Repository: [TBSI-Sunwoda-Battery-Dataset (GitHub)](https://github.com/terencetaothucb/TBSI-Sunwoda-Battery-Dataset)
* Zenodo Access Link: [Zenodo 10715209](https://zenodo.org/records/10715209)

If you store the dataset in another directory, pass `--data-dir` manually:
```bash
python run.py --data-dir /path/to/TBSI-Sunwoda-Battery-Dataset-main/TBSI-Sunwoda-Battery-Dataset-main
```

## Run Training And Evaluation

Run all runnable core models:

```bash
python run.py --test-sheet B1T25
```

Run a faster subset:

```bash
python run.py --test-sheet B1T25 --models fast
```

Run custom models only:

```bash
python run.py --test-sheet B1T25 --models PatchTST,PatchTSSA,LMM_PatchTSSA
```

Force retraining instead of reusing cached outputs:

```bash
python run.py --test-sheet B1T25 --force-retrain
```

Use a custom dataset location and result folder:

```bash
python run.py --test-sheet B1T25 --data-dir ./data/TBSI-Sunwoda-Battery-Dataset-main/TBSI-Sunwoda-Battery-Dataset-main --save-dir ./results
```

## Baseline Models & Literature References

This benchmark compares the proposed `LMM-PatchTSSA` model against multiple state-of-the-art time-series baseline models evaluated in our paper. 

Below are the paper details and implementation references for all benchmarked models:

| Model Name | Paper Link | Implementation Reference |
| :--- | :--- | :--- |
| **PatchTST** | [A Time Series is Worth 64 Words (ICLR 2023)](https://arxiv.org/pdf/2211.14730.pdf) | [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) |
| **PatchTSSA** | [Intra- and Inter-Cycle Enhanced TSSA for SOH Estimation (IEEE TIE 2024)](https://ieeexplore.ieee.org/abstract/document/10817647/) | This repository |
| **Informer** | [Informer: Beyond Efficient Transformer (AAAI 2021)](https://ojs.aaai.org/index.php/AAAI/article/view/17325/17132) | [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) |
| **TimesNet** | [TimesNet: Temporal 2D-Variation Modeling (ICLR 2023)](https://openreview.net/pdf?id=ju_Uqw384Oq) | [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) |
| **Mamba / S6** | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces (arXiv 2023)](https://arxiv.org/abs/2312.00752) | [johnma2006/mamba-minimal](https://github.com/johnma2006/mamba-minimal) |
| **PINN** | [Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis (Nature Communications 2024)](https://doi.org/10.1038/s41467-024-48779-z) | [wang-fujin/PINN4SOH](https://github.com/wang-fujin/PINN4SOH) |

### Released Baseline Results Policy
- **Runnable Models**: PatchTST, PatchTSSA, LMM_PatchTST, LMM_PatchTSSA, Informer, TimesNet, and Mamba are natively implemented in `models/` and can be trained and evaluated via `run.py`.
- **Pre-exported Baselines**: Pre-exported prediction CSV files for PINN and other baselines are deposited in `released_results/B1T25/` for direct figure reproduction.
- **Figure Reproduction**: `plot_results.py` seamlessly merges model outputs and released baseline CSVs to generate unified publication-ready PDF figures.

## Regenerate Figures Only

If prediction CSV/curve files already exist, regenerate the PDF figures without retraining:

```bash
python plot_results.py --curve-csv ./results/B1T25_same_temp_holdout_all_models_full_curve.csv
```

To regenerate the complete paper-style comparison using the released baseline results:

```bash
python plot_results.py --curve-csv ./released_results/B1T25/B1T25_same_temp_holdout_all_models_full_curve.csv
```

## Outputs

The script exports:

- model checkpoints in `results/*.pth`
- per-model predictions in `results/*_predictions.csv`
- aggregated metrics in `results/*_metrics.csv`
- full-curve files in `results/*_full_curve.csv`
- publication-ready PDF figures in `results/*_all_models.pdf` and `results/*_all_models_zoom.pdf`
- released baseline CSVs in `released_results/`

## Notes

- The code uses relative paths only, so it can be moved to GitHub directly.
- `LMM_PatchTSSA` reuses `PatchTSSA` weights when available.
- The plotting script keeps the full-view and zoom-view figures on the same canvas size for consistent paper layout.
- The public release follows a hybrid strategy: core models are runnable, while additional paper baselines are provided as released result files for figure reproduction.
- Recommended GitHub repository description: `Minimal runnable release for LMM-PatchTSSA for battery SOH prediction on the Sunwoda dataset, with released baseline results for figure reproduction.`
