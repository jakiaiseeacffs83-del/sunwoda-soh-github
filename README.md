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

## Dataset Placement

Download the open-source TBSI-Sunwoda dataset and place the two Excel files under:

```text
data/TBSI-Sunwoda-Battery-Dataset-main/TBSI-Sunwoda-Battery-Dataset-main/
  Features.xlsx
  Labels.xlsx
```

You can also keep the dataset anywhere else and pass `--data-dir` manually.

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

## Released Baseline Results

The repository does not include runnable training implementations for every paper baseline. Instead, the public release contains:

- runnable code for `PatchTST`, `PatchTSSA`, `LMM_PatchTST`, and `LMM_PatchTSSA`
- released CSV prediction/metric files for the additional baselines shown in the paper figures

This allows readers to reproduce the comparison figures without exposing the full baseline training codebase.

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
