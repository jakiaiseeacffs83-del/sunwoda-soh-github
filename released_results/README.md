This folder stores released CSV results for the additional baselines used in the paper figures.

Public release policy:

- Runnable code is provided for the core PatchTST-family models.
- Additional baselines are provided as exported prediction and metric files.
- `plot_results.py` can regenerate comparison figures directly from these released CSV files.

Current release:

- `B1T25/`
  - per-model `*_predictions.csv`
  - aggregated `*_metrics.csv`
  - full-curve `*_full_curve.csv`
