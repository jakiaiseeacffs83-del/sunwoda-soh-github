import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 1.8
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['savefig.dpi'] = 600

PREFERRED_MODEL_ORDER = [
    'Informer',
    'DLinear',
    'TimesNet',
    'PatchTST',
    'PatchTSSA',
    'LMM_PatchTST',
    'LMM_PatchTSSA',
    'Mamba',
    'PINN',
]
COLORS = ['#3C5488', '#4DBBD5', '#00A087', '#F39B7F', '#8491B4', '#91D1C2', '#E64B35', '#8c564b', '#e377c2']
LINESTYLES = ['--', '--', '--', '--', '--', '--', '-', '-', '-.']


def infer_test_sheet(curve_csv):
    file_name = os.path.basename(curve_csv)
    if '_same_temp_holdout_' in file_name:
        return file_name.split('_same_temp_holdout_')[0]
    return os.path.splitext(file_name)[0]


def load_prediction_bank(curve_csv):
    df = pd.read_csv(curve_csv)
    if 'GroundTruth' not in df.columns:
        raise ValueError(f'`GroundTruth` column is missing in {curve_csv}')

    prediction_columns = [col for col in df.columns if col not in {'CycleIndex', 'GroundTruth'}]
    if not prediction_columns:
        raise ValueError(f'No prediction columns found in {curve_csv}')

    valid_mask = df[prediction_columns].notna().any(axis=1).to_numpy()
    target_indices = np.where(valid_mask)[0]
    if target_indices.size == 0:
        raise ValueError(f'No valid prediction rows found in {curve_csv}')

    prediction_bank = {}
    for column in prediction_columns:
        series = df.loc[valid_mask, column]
        if series.notna().any():
            prediction_bank[column] = series.to_numpy(dtype=np.float32)

    return df['GroundTruth'].to_numpy(dtype=np.float32), target_indices, prediction_bank


def get_model_order(prediction_bank):
    ordered = [name for name in PREFERRED_MODEL_ORDER if name in prediction_bank]
    extras = sorted(name for name in prediction_bank if name not in PREFERRED_MODEL_ORDER)
    return ordered + extras


def plot_style_comparison(full_soh, target_indices, prediction_bank, save_dir, test_sheet, zoom_window=180):
    pred_full_bank = {}
    for model_name, preds in prediction_bank.items():
        pred_full = np.full_like(full_soh, fill_value=np.nan, dtype=np.float32)
        pred_full[target_indices] = preds
        pred_full_bank[model_name] = pred_full

    model_order = get_model_order(prediction_bank)
    figure_size = (7, 5.4)

    def draw_figure(left, right, output_name, is_zoom=False):
        plt.figure(figsize=figure_size, dpi=600)
        plt.plot(
            range(left, right),
            full_soh[left:right],
            color='black',
            linestyle='-',
            linewidth=2.5,
            label='Ground Truth',
            zorder=10,
        )

        for i, model_name in enumerate(model_order):
            y_pred = pred_full_bank[model_name][left:right]
            plt.plot(
                range(left, right),
                y_pred,
                color=COLORS[i % len(COLORS)],
                linestyle=LINESTYLES[i % len(LINESTYLES)],
                label=model_name,
                alpha=0.9,
            )

        y_values = [full_soh[left:right]]
        for model_name in model_order:
            y_values.append(pred_full_bank[model_name][left:right])
        y_concat = np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in y_values])
        y_concat = y_concat[np.isfinite(y_concat)]
        if y_concat.size > 0:
            y_min = float(np.min(y_concat))
            y_max = float(np.max(y_concat))
            y_span = max(y_max - y_min, 1e-3)
            if is_zoom:
                lower_pad = 0.42 * y_span
                upper_pad = 0.16 * y_span
            else:
                lower_pad = 0.06 * y_span
                upper_pad = 0.10 * y_span
            plt.ylim(y_min - lower_pad, y_max + upper_pad)

        plt.legend(
            loc='lower left',
            frameon=True,
            fontsize=7.5,
            ncol=2,
            borderpad=0.6,
            labelspacing=0.35,
            handlelength=1.6,
            handletextpad=0.5,
            prop={'family': 'Times New Roman', 'weight': 'bold'},
        )
        plt.xlabel('Cycle Number', fontsize=12, fontweight='bold')
        plt.ylabel('SOH Value', fontsize=12, fontweight='bold')
        plt.grid(True, linestyle=':', alpha=0.5)
        plt.tight_layout()
        out_path = os.path.join(save_dir, output_name)
        plt.savefig(out_path, format='pdf')
        plt.close()
        print(f'Generated: {out_path}')

    draw_figure(0, len(full_soh), f'{test_sheet}_same_temp_holdout_all_models.pdf', is_zoom=False)
    left = max(0, len(full_soh) - zoom_window)
    right = len(full_soh)
    draw_figure(left, right, f'{test_sheet}_same_temp_holdout_all_models_zoom.pdf', is_zoom=True)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Regenerate Sunwoda SOH comparison figures from an exported full-curve CSV.'
    )
    parser.add_argument(
        '--curve-csv',
        required=True,
        help='Path to `*_same_temp_holdout_all_models_full_curve.csv` or a similar exported curve file.',
    )
    parser.add_argument(
        '--save-dir',
        default=None,
        help='Directory used to save the PDF figures. Defaults to the CSV parent directory.',
    )
    parser.add_argument(
        '--test-sheet',
        default=None,
        help='Optional battery name. If omitted, it is inferred from the CSV filename.',
    )
    parser.add_argument(
        '--zoom-window',
        type=int,
        default=180,
        help='Number of cycles shown in the zoomed PDF.',
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    curve_csv = os.path.abspath(args.curve_csv)
    save_dir = os.path.abspath(args.save_dir) if args.save_dir else os.path.dirname(curve_csv)
    os.makedirs(save_dir, exist_ok=True)

    test_sheet = args.test_sheet or infer_test_sheet(curve_csv)
    full_soh, target_indices, prediction_bank = load_prediction_bank(curve_csv)
    plot_style_comparison(
        full_soh=full_soh,
        target_indices=target_indices,
        prediction_bank=prediction_bank,
        save_dir=save_dir,
        test_sheet=test_sheet,
        zoom_window=args.zoom_window,
    )


if __name__ == '__main__':
    main()
