import argparse
import io
import math
import os
import random
import re
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter


if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)

from models import (
    PatchTST,
    TSSA_PatchTST,
    LLM_PatchTST,
    LLM_TSSA_PatchTST,
    Informer,
    TimesNet,
    Mamba,
    PINN,
)


plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 1.8
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['savefig.dpi'] = 600

GLOBAL_SEED = 42
FAST_ACTIVE_MODELS = ['PatchTST', 'PatchTSSA', 'LMM_PatchTSSA']
PAPER_MODELS = [
    'PatchTST',
    'PatchTSSA',
    'LMM_PatchTST',
    'LMM_PatchTSSA',
    'Informer',
    'TimesNet',
    'Mamba',
    'PINN',
]
COLORS = ['#3C5488', '#4DBBD5', '#00A087', '#F39B7F']
LINESTYLES = ['--', '--', '-', '-']
MODEL_REGISTRY = OrderedDict([
    ('PatchTST', PatchTST),
    ('PatchTSSA', TSSA_PatchTST),
    ('LMM_PatchTST', LLM_PatchTST),
    ('LMM_PatchTSSA', LLM_TSSA_PatchTST),
    ('Informer', Informer),
    ('TimesNet', TimesNet),
    ('Mamba', Mamba),
    ('PINN', PINN),
])
MODEL_TRAINING_OVERRIDES = {
    'PatchTST': {'epochs': 8, 'lr': 1e-3, 'weight_decay': 0.0},
    'PatchTSSA': {'epochs': 10, 'lr': 8e-4, 'weight_decay': 0.0},
    'LMM_PatchTST': {'epochs': 10, 'lr': 4e-4, 'weight_decay': 1e-4},
    'LMM_PatchTSSA': {'epochs': 12, 'lr': 4e-4, 'weight_decay': 1e-4, 'warmup_epochs': 3},
    'Informer': {'epochs': 10, 'lr': 1e-3, 'weight_decay': 0.0},
    'TimesNet': {'epochs': 10, 'lr': 1e-3, 'weight_decay': 0.0},
    'Mamba': {'epochs': 10, 'lr': 8e-4, 'weight_decay': 0.0},
    'PINN': {'epochs': 10, 'lr': 1e-3, 'weight_decay': 1e-4},
}
DEFAULT_DATA_DIR = os.path.join(
    ROOT_DIR,
    'data',
    'TBSI-Sunwoda-Battery-Dataset-main',
    'TBSI-Sunwoda-Battery-Dataset-main',
)
DEFAULT_SAVE_DIR = os.path.join(ROOT_DIR, 'results')


def set_seed(seed=GLOBAL_SEED):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_data_files(data_dir):
    feature_file = os.path.join(data_dir, 'Features.xlsx')
    label_file = os.path.join(data_dir, 'Labels.xlsx')
    if not os.path.exists(feature_file) or not os.path.exists(label_file):
        raise FileNotFoundError(
            'Cannot find Sunwoda dataset files. '
            f'Expected `Features.xlsx` and `Labels.xlsx` under: {data_dir}'
        )
    return feature_file, label_file


def parse_active_models(models_arg):
    if models_arg is None:
        return list(MODEL_REGISTRY.keys())

    key = models_arg.strip().lower()
    if key == 'all':
        return list(MODEL_REGISTRY.keys())
    if key == 'fast':
        return FAST_ACTIVE_MODELS

    requested = [item.strip() for item in models_arg.split(',') if item.strip()]
    invalid = [name for name in requested if name not in MODEL_REGISTRY]
    if invalid:
        raise ValueError(
            f'Unknown model(s): {invalid}. Available models: {list(MODEL_REGISTRY.keys())}'
        )
    return requested


def cal_eval(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mse = mean_squared_error(y_true, y_pred)
    return {
        'R2': r2_score(y_true, y_pred),
        'RMSE': math.sqrt(mse),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def extract_temperature_group(sheet_names, test_sheet):
    match = re.search(r'T(\d+)$', test_sheet)
    if match is None:
        raise ValueError(f'无法从测试电池名 {test_sheet} 解析温度分组。')
    suffix = f'T{match.group(1)}'
    group = [s for s in sheet_names if s.endswith(suffix)]
    if test_sheet not in group:
        raise ValueError(f'{test_sheet} 不在同温度分组中。')
    return group


def load_battery_sheet(feature_file, label_file, sheet_name):
    feat_df = pd.read_excel(feature_file, sheet_name=sheet_name)
    label_df = pd.read_excel(label_file, sheet_name=sheet_name)
    feat_df.columns = feat_df.columns.astype(str).str.strip()
    label_df.columns = label_df.columns.astype(str).str.strip()
    if 'Capacity' not in label_df.columns:
        raise ValueError(f'{sheet_name} 缺少 Capacity 列，无法构造 SOH。')
    features = feat_df.astype(np.float32).values
    capacity = label_df['Capacity'].astype(np.float32).values.reshape(-1, 1)
    soh = (capacity / float(capacity[0, 0])).astype(np.float32)
    return features, soh


def build_windows_single_battery(features, soh, seq_len=16, pred_len=1):
    x_list, y_list, xm_list, ym_list, idx_list = [], [], [], [], []
    time_dim = 4
    n_total = len(features)
    for i in range(seq_len, n_total - pred_len + 1):
        x_seq = features[i - seq_len:i]
        y_seq = soh[i:i + pred_len]
        x_mark = np.zeros((seq_len, time_dim), dtype=np.float32)
        y_mark = np.zeros((pred_len, time_dim), dtype=np.float32)
        x_list.append(x_seq)
        y_list.append(y_seq)
        xm_list.append(x_mark)
        ym_list.append(y_mark)
        idx_list.append(i)
    return (
        np.asarray(x_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(xm_list, dtype=np.float32),
        np.asarray(ym_list, dtype=np.float32),
        np.asarray(idx_list, dtype=np.int64),
    )


class Config:
    def __init__(self, data_dim, batch_size, seq_len=16, pred_len=1):
        self.seq_len = seq_len
        self.label_len = max(1, seq_len // 2)
        self.pred_len = pred_len
        self.freq = 'h'
        self.enc_in = data_dim
        self.dec_in = data_dim
        self.c_out = 1
        self.d_model = 64
        self.n_heads = 8
        self.e_layers = 2
        self.d_layers = 1
        self.d_ff = 64
        self.factor = 5
        self.dropout = 0.1
        self.activation = 'gelu'
        self.output_attention = False
        self.task_name = 'short_term_forecast'
        self.moving_avg = 9
        self.channel_independence = 0
        self.embed = 'timeF'
        self.batch_size = batch_size
        self.distil = False
        self.top_k = 3
        self.num_kernels = 4
        self.expand = 2
        self.d_conv = 4


class ForecastBackboneRegressor(nn.Module):
    def __init__(self, backbone_module, config):
        super().__init__()
        self.config = config
        self.backbone = backbone_module.Model(config)
        hidden_dim = max(16, config.d_model // 2)
        self.reg_head = nn.Sequential(
            nn.LazyLinear(hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        features = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        if features.ndim == 3:
            features = features[:, -1, :]
        return self.reg_head(features)


def build_decoder_inputs(xb, xmb, label_len, pred_len, data_dim):
    known_tokens = xb[:, -label_len:, :]
    zeros = torch.zeros((xb.size(0), pred_len, data_dim), dtype=xb.dtype, device=xb.device)
    x_dec = torch.cat([known_tokens, zeros], dim=1)

    known_marks = xmb[:, -label_len:, :]
    future_marks = torch.zeros((xb.size(0), pred_len, xmb.size(-1)), dtype=xmb.dtype, device=xmb.device)
    x_mark_dec = torch.cat([known_marks, future_marks], dim=1)
    return x_dec, x_mark_dec


def build_train_val_loaders(x_tensor, y_tensor, xm_tensor, ym_tensor, batch_size, val_ratio=0.15):
    n_samples = len(x_tensor)
    n_val = max(1, int(n_samples * val_ratio))
    n_train = max(1, n_samples - n_val)

    generator = torch.Generator()
    generator.manual_seed(GLOBAL_SEED)
    perm = torch.randperm(n_samples, generator=generator)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    train_dataset = TensorDataset(x_tensor[train_idx], y_tensor[train_idx], xm_tensor[train_idx], ym_tensor[train_idx])
    val_dataset = TensorDataset(x_tensor[val_idx], y_tensor[val_idx], xm_tensor[val_idx], ym_tensor[val_idx])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    return train_loader, val_loader


def evaluate_model(model, data_loader, config, device):
    model.eval()
    losses = []
    preds, trues = [], []
    criterion = nn.MSELoss()
    with torch.no_grad():
        for xb, yb, xmb, ymb in data_loader:
            xb, yb, xmb, ymb = xb.to(device), yb.to(device), xmb.to(device), ymb.to(device)
            x_dec, x_mark_dec = build_decoder_inputs(xb, xmb, config.label_len, config.pred_len, config.dec_in)
            pred = model(xb, xmb, x_dec, x_mark_dec)
            target = yb[:, -1, :]
            losses.append(criterion(pred, target).item())
            preds.append(pred.detach().cpu().numpy())
            trues.append(target.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0).reshape(-1)
    trues = np.concatenate(trues, axis=0).reshape(-1)
    return float(np.mean(losses)), preds, trues


def set_trainable_for_stage(model, model_name, freeze_backbone):
    for param in model.parameters():
        param.requires_grad = True

    if freeze_backbone and model_name.startswith('LMM_'):
        for name, param in model.named_parameters():
            if name.startswith('backbone.') and '.llm.' not in name:
                param.requires_grad = False


def load_partial_state_dict(model, state_dict):
    current = model.state_dict()
    matched = {
        key: value for key, value in state_dict.items()
        if (
            key in current
            and not isinstance(current[key], (UninitializedParameter, UninitializedBuffer))
            and hasattr(current[key], 'shape')
            and current[key].shape == value.shape
        )
    }
    current.update(matched)
    model.load_state_dict(current)
    return len(matched)


def initialize_lazy_modules(model, data_loader, config, device):
    model.eval()
    with torch.no_grad():
        xb, yb, xmb, ymb = next(iter(data_loader))
        xb, xmb = xb.to(device), xmb.to(device)
        x_dec, x_mark_dec = build_decoder_inputs(xb, xmb, config.label_len, config.pred_len, config.dec_in)
        _ = model(xb, xmb, x_dec, x_mark_dec)


def train_and_predict_model(
    model_name,
    backbone_module,
    config,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs,
    lr,
    warm_start_state=None,
    warm_start_name=None,
):
    set_seed(GLOBAL_SEED)
    overrides = MODEL_TRAINING_OVERRIDES.get(model_name, {})
    epochs = overrides.get('epochs', epochs)
    lr = overrides.get('lr', lr)
    weight_decay = overrides.get('weight_decay', 0.0)
    warmup_epochs = overrides.get('warmup_epochs', 0)
    patience = overrides.get('patience', 3)

    model = ForecastBackboneRegressor(backbone_module, config).to(device)
    initialize_lazy_modules(model, train_loader, config, device)
    if warm_start_state is not None:
        matched = load_partial_state_dict(model, warm_start_state)
        print(f'  [热启动] {model_name} <- {warm_start_name}, 匹配参数 {matched} 个')

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    best_state = None
    best_loss = float('inf')
    best_val = float('inf')
    patience_counter = 0

    init_val_loss, _, _ = evaluate_model(model, val_loader, config, device)
    best_val = init_val_loss
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f'  [{model_name}] 初始验证损失: {init_val_loss:.6f}')

    for epoch in range(epochs):
        freeze_backbone = epoch < warmup_epochs
        set_trainable_for_stage(model, model_name, freeze_backbone)
        model.train()
        epoch_losses = []
        for xb, yb, xmb, ymb in train_loader:
            xb, yb, xmb, ymb = xb.to(device), yb.to(device), xmb.to(device), ymb.to(device)
            x_dec, x_mark_dec = build_decoder_inputs(xb, xmb, config.label_len, config.pred_len, config.dec_in)
            target = yb[:, -1, :]

            optimizer.zero_grad()
            pred = model(xb, xmb, x_dec, x_mark_dec)
            loss = criterion(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = float(np.mean(epoch_losses))
        val_loss, _, _ = evaluate_model(model, val_loader, config, device)
        if val_loss < best_val:
            best_val = val_loss
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            improved_tag = 'best'
        else:
            patience_counter += 1
            improved_tag = f'patience {patience_counter}/{patience}'

        stage_name = 'warmup' if freeze_backbone else 'finetune'
        if (epoch + 1) % 1 == 0:
            print(
                f'  [{model_name}] Epoch {epoch + 1:02d}/{epochs}, '
                f'stage={stage_name}, Train Loss={avg_loss:.6f}, Val Loss={val_loss:.6f}, '
                f'best={best_val:.6f}, {improved_tag}, lr={lr:.1e}, wd={weight_decay:.1e}'
            )

        if patience_counter >= patience:
            print(f'  [{model_name}] 早停触发，停止于 epoch {epoch + 1}')
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    _, preds, trues = evaluate_model(model, test_loader, config, device)
    return model, preds, trues, cal_eval(trues, preds)


def load_cached_model_outputs(model_path, pred_csv):
    if not (os.path.exists(model_path) and os.path.exists(pred_csv)):
        return None

    pred_df = pd.read_csv(pred_csv)
    if not {'TrueSOH', 'PredSOH'}.issubset(pred_df.columns):
        return None

    preds = pred_df['PredSOH'].to_numpy(dtype=np.float32)
    trues = pred_df['TrueSOH'].to_numpy(dtype=np.float32)
    metrics = cal_eval(trues, preds)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict) and 'metrics' in checkpoint:
            metrics = checkpoint['metrics']

    return preds, trues, metrics


def plot_style_comparison(full_soh, target_indices, prediction_bank, save_dir, test_sheet, zoom_window=180):
    pred_full_bank = {}
    for model_name, preds in prediction_bank.items():
        pred_full = np.full_like(full_soh, fill_value=np.nan, dtype=np.float32)
        pred_full[target_indices] = preds
        pred_full_bank[model_name] = pred_full

    # Keep the exported full-view and zoom-view figures on the same canvas size.
    # Otherwise, differing figsize values plus tight bounding-box cropping make the
    # two PDF panels end up with inconsistent aspect ratios in LaTeX.
    figure_size = (7, 5.4)

    def draw_figure(left, right, output_name, with_title, is_zoom=False):
        plt.figure(figsize=figure_size, dpi=600)
        plt.plot(
            range(left, right),
            full_soh[left:right],
            color='black',
            linestyle='-',
            linewidth=2.5,
            label='Ground Truth',
            zorder=10
        )

        for i, model_name in enumerate(PAPER_MODELS):
            if model_name not in pred_full_bank:
                continue
            y_pred = pred_full_bank[model_name][left:right]
            plt.plot(
                range(left, right),
                y_pred,
                color=COLORS[i % len(COLORS)],
                linestyle=LINESTYLES[i % len(LINESTYLES)],
                label=model_name,
                alpha=0.9
            )

        y_values = [full_soh[left:right]]
        for model_name in PAPER_MODELS:
            if model_name in pred_full_bank:
                y_values.append(pred_full_bank[model_name][left:right])
        y_concat = np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in y_values])
        y_concat = y_concat[np.isfinite(y_concat)]
        if y_concat.size > 0:
            y_min = float(np.min(y_concat))
            y_max = float(np.max(y_concat))
            y_span = max(y_max - y_min, 1e-3)
            if is_zoom:
                # Add extra lower headroom in the zoom figure so the lower-left
                # legend can sit below the curves instead of covering them.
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
            prop={'family': 'Times New Roman', 'weight': 'bold'}
        )
        plt.xlabel('Cycle Number', fontsize=12, fontweight='bold')
        plt.ylabel('SOH Value', fontsize=12, fontweight='bold')
        if with_title:
            plt.title(f'Sunwoda Hold-Out Validation ({test_sheet})', fontsize=12, fontweight='bold')
        plt.grid(True, linestyle=':', alpha=0.5)
        plt.tight_layout()
        out_path = os.path.join(save_dir, output_name)
        plt.savefig(out_path, format='pdf')
        plt.close()
        print(f'🖼️ 图像已保存: {out_path}')

    draw_figure(0, len(full_soh), f'{test_sheet}_same_temp_holdout_all_models.pdf', with_title=False, is_zoom=False)

    left = max(0, len(full_soh) - zoom_window)
    right = len(full_soh)
    draw_figure(left, right, f'{test_sheet}_same_temp_holdout_all_models_zoom.pdf', with_title=False, is_zoom=True)


def run_leave_one_battery_out_same_temp(
    test_sheet='B1T25',
    seq_len=16,
    pred_len=1,
    batch_size=256,
    epochs=20,
    lr=1e-3,
    force_retrain=False,
    active_models=None,
    data_dir=DEFAULT_DATA_DIR,
    save_dir=DEFAULT_SAVE_DIR,
):
    set_seed(GLOBAL_SEED)

    data_dir = os.path.abspath(data_dir)
    save_dir = os.path.abspath(save_dir)
    feature_file, label_file = resolve_data_files(data_dir)
    os.makedirs(save_dir, exist_ok=True)

    xls = pd.ExcelFile(feature_file)
    all_sheets = xls.sheet_names
    same_temp_group = extract_temperature_group(all_sheets, test_sheet)
    train_sheets = [s for s in same_temp_group if s != test_sheet]

    print('📘 Sunwoda 外部验证设置')
    print(f'   测试电池: {test_sheet}')
    print(f'   同温度训练电池: {train_sheets}')
    print(f'   数据目录: {data_dir}')
    print(f'   输出目录: {save_dir}')

    raw_train_features = []
    battery_data = {}
    for sheet in same_temp_group:
        feat, soh = load_battery_sheet(feature_file, label_file, sheet)
        battery_data[sheet] = {'features': feat, 'soh': soh}
        if sheet in train_sheets:
            raw_train_features.append(feat)

    scaler = MinMaxScaler()
    scaler.fit(np.concatenate(raw_train_features, axis=0))

    train_x_all, train_y_all, train_xm_all, train_ym_all = [], [], [], []
    test_bundle = None
    test_full_soh = None

    for sheet in same_temp_group:
        features = scaler.transform(battery_data[sheet]['features']).astype(np.float32)
        soh = battery_data[sheet]['soh']
        bundle = build_windows_single_battery(features, soh, seq_len=seq_len, pred_len=pred_len)
        x_arr, y_arr, xm_arr, ym_arr, idx_arr = bundle
        if sheet == test_sheet:
            test_bundle = bundle
            test_full_soh = soh.reshape(-1)
        else:
            train_x_all.append(x_arr)
            train_y_all.append(y_arr)
            train_xm_all.append(xm_arr)
            train_ym_all.append(ym_arr)

    x_train = torch.tensor(np.concatenate(train_x_all, axis=0), dtype=torch.float32)
    y_train = torch.tensor(np.concatenate(train_y_all, axis=0), dtype=torch.float32)
    xm_train = torch.tensor(np.concatenate(train_xm_all, axis=0), dtype=torch.float32)
    ym_train = torch.tensor(np.concatenate(train_ym_all, axis=0), dtype=torch.float32)
    x_test = torch.tensor(test_bundle[0], dtype=torch.float32)
    y_test = torch.tensor(test_bundle[1], dtype=torch.float32)
    xm_test = torch.tensor(test_bundle[2], dtype=torch.float32)
    ym_test = torch.tensor(test_bundle[3], dtype=torch.float32)
    target_indices = test_bundle[4]

    train_loader, val_loader = build_train_val_loaders(
        x_train, y_train, xm_train, ym_train, batch_size=batch_size, val_ratio=0.15
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test, xm_test, ym_test),
        batch_size=batch_size,
        shuffle=False
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dim = x_train.shape[-1]
    print(f'🖥️ 使用设备: {device}')
    print(f'📊 输入维度: {data_dim} 个物理特征，不使用历史 SOH')
    print(f'📈 训练样本数: {len(x_train)}, 测试样本数: {len(x_test)}')
    print(f'📈 训练/验证划分: {len(train_loader.dataset)} / {len(val_loader.dataset)}')
    print(f'♻️ 结果复用模式: {"关闭，强制重训" if force_retrain else "开启，优先复用已有 pth/csv"}')
    active_models = active_models or list(MODEL_REGISTRY.keys())
    print(f'📦 当前运行模型集合: {active_models}')

    prediction_bank = OrderedDict()
    metrics_rows = []
    cached_state_bank = {}

    selected_registry = OrderedDict((name, MODEL_REGISTRY[name]) for name in active_models if name in MODEL_REGISTRY)

    for model_idx, (model_name, backbone_module) in enumerate(selected_registry.items(), start=1):
        print(f"\n{'=' * 72}")
        print(f'🔁 模型进度: {model_idx}/{len(selected_registry)} -> {model_name}')
        model_path = os.path.join(save_dir, f'{test_sheet}_{model_name}_model.pth')
        pred_csv = os.path.join(save_dir, f'{test_sheet}_{model_name}_predictions.csv')
        cached_outputs = None if force_retrain else load_cached_model_outputs(model_path, pred_csv)

        config = Config(data_dim=data_dim, batch_size=batch_size, seq_len=seq_len, pred_len=pred_len)
        if cached_outputs is not None:
            preds, trues, metrics = cached_outputs
            print(f'♻️ 复用已有结果: {model_name}')
            print(f'   模型文件: {model_path}')
            print(f'   预测文件: {pred_csv}')
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                cached_state_bank[model_name] = checkpoint['model_state_dict']
        else:
            print(f'🚀 开始训练模型: {model_name}')
            warm_start_state = None
            warm_start_name = None
            if model_name == 'LMM_PatchTSSA':
                warm_start_name = 'PatchTSSA'
                warm_start_state = cached_state_bank.get('PatchTSSA')
                if warm_start_state is None:
                    base_path = os.path.join(save_dir, f'{test_sheet}_PatchTSSA_model.pth')
                    if os.path.exists(base_path):
                        checkpoint = torch.load(base_path, map_location='cpu', weights_only=False)
                        warm_start_state = checkpoint.get('model_state_dict')
                if warm_start_state is None:
                    print('  [提示] 未找到 PatchTSSA 热启动权重，LMM_PatchTSSA 将从随机初始化训练。')

            model, preds, trues, metrics = train_and_predict_model(
                model_name, backbone_module, config, train_loader, val_loader, test_loader,
                device, epochs, lr, warm_start_state=warm_start_state, warm_start_name=warm_start_name
            )

            torch.save({
                'model_state_dict': model.state_dict(),
                'metrics': metrics,
                'test_sheet': test_sheet,
                'train_sheets': train_sheets,
                'seq_len': seq_len,
                'pred_len': pred_len,
                'model_name': model_name,
            }, model_path)

            pred_df = pd.DataFrame({
                'CycleIndex': target_indices,
                'TrueSOH': trues,
                'PredSOH': preds,
            })
            pred_df.to_csv(pred_csv, index=False)
            print(f'💾 {model_name} 预测结果已保存: {pred_csv}')
            print(f'🧠 {model_name} 模型已保存: {model_path}')
            cached_state_bank[model_name] = model.state_dict()

        prediction_bank[model_name] = preds
        metrics_rows.append({
            'Model': model_name,
            'TestBattery': test_sheet,
            'TrainBatteries': ';'.join(train_sheets),
            'SeqLen': seq_len,
            **metrics
        })

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_csv = os.path.join(save_dir, f'{test_sheet}_same_temp_holdout_all_models_metrics.csv')
    metrics_df.to_csv(metrics_csv, index=False)
    print(f'💾 多模型指标已保存: {metrics_csv}')
    paper_metrics_df = metrics_df[metrics_df['Model'].isin(PAPER_MODELS)].copy()
    paper_metrics_csv = os.path.join(save_dir, f'{test_sheet}_same_temp_holdout_deep_models_metrics.csv')
    paper_metrics_df.to_csv(paper_metrics_csv, index=False)
    print(f'💾 主文深度学习模型指标已保存: {paper_metrics_csv}')

    combined_df = pd.DataFrame({'CycleIndex': np.arange(len(test_full_soh)), 'GroundTruth': test_full_soh})
    for model_name, preds in prediction_bank.items():
        pred_full = np.full_like(test_full_soh, fill_value=np.nan, dtype=np.float32)
        pred_full[target_indices] = preds
        combined_df[model_name] = pred_full
    combined_csv = os.path.join(save_dir, f'{test_sheet}_same_temp_holdout_all_models_full_curve.csv')
    combined_df.to_csv(combined_csv, index=False)
    print(f'💾 多模型全曲线已保存: {combined_csv}')
    paper_columns = ['CycleIndex', 'GroundTruth'] + [name for name in PAPER_MODELS if name in combined_df.columns]
    paper_curve_csv = os.path.join(save_dir, f'{test_sheet}_same_temp_holdout_deep_models_full_curve.csv')
    combined_df[paper_columns].to_csv(paper_curve_csv, index=False)
    print(f'💾 主文深度学习模型全曲线已保存: {paper_curve_csv}')

    plot_style_comparison(test_full_soh, target_indices, prediction_bank, save_dir, test_sheet)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Run single-battery same-temperature SOH validation on the Sunwoda dataset.'
    )
    parser.add_argument('--test-sheet', default='B1T25', help='Battery sheet name used for testing.')
    parser.add_argument('--seq-len', type=int, default=16, help='Input window length.')
    parser.add_argument('--pred-len', type=int, default=1, help='Prediction horizon.')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size.')
    parser.add_argument('--epochs', type=int, default=20, help='Maximum training epochs.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Base learning rate.')
    parser.add_argument(
        '--models',
        default='all',
        help='`all`, `fast`, or a comma-separated list such as `PatchTST,PatchTSSA,LMM_PatchTSSA`.',
    )
    parser.add_argument(
        '--data-dir',
        default=DEFAULT_DATA_DIR,
        help='Directory containing `Features.xlsx` and `Labels.xlsx`.',
    )
    parser.add_argument(
        '--save-dir',
        default=DEFAULT_SAVE_DIR,
        help='Directory used to save checkpoints, CSV files, and PDF figures.',
    )
    parser.add_argument(
        '--force-retrain',
        action='store_true',
        help='Ignore cached checkpoints/CSVs and retrain all selected models.',
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    active_models = parse_active_models(args.models)
    run_leave_one_battery_out_same_temp(
        test_sheet=args.test_sheet,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        force_retrain=args.force_retrain,
        active_models=active_models,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
    )


if __name__ == '__main__':
    main()
