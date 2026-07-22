# -*- coding: utf-8 -*-
"""
Physics-Informed Neural Network (PINN) baseline for battery SOH estimation.

This implementation embeds a simple empirical capacity-fade physics prior
into the loss function while using a standard neural network backbone for
the data-driven component.

Physics prior:
    Q(k) = Q_0 · exp(-α·√k)          (square-root-of-cycle capacity fade model)

The PINN loss is:
    L = L_data + λ · L_physics

where L_physics penalises deviation of the predicted SOH trajectory from the
empirical fade law.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from layers.Embed import DataEmbedding


class Model(nn.Module):
    """
    PINN for SOH estimation.

    Architecture:
        DataEmbedding → multi-layer MLP with residual connections → Linear head.
    """

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        d_model = configs.d_model
        d_ff = configs.d_ff
        n_layers = configs.e_layers
        dropout = configs.dropout

        self.enc_embedding = DataEmbedding(
            configs.enc_in, d_model, configs.embed,
            configs.freq, dropout,
        )

        layers = []
        for _ in range(n_layers):
            layers.append(ResidualMLPBlock(d_model, d_ff, dropout))
        self.mlp_layers = nn.Sequential(*layers)

        self.norm = nn.LayerNorm(d_model)

        if (self.task_name == 'long_term_forecast'
                or self.task_name == 'short_term_forecast'):
            self.predict_linear = nn.Linear(self.seq_len, self.pred_len + self.seq_len)
            self.projection = nn.Linear(d_model, configs.c_out, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(0, 2, 1)

        enc_out = self.mlp_layers(enc_out)
        enc_out = self.norm(enc_out)

        dec_out = self.projection(enc_out)

        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len + self.seq_len, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len + self.seq_len, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if (self.task_name == 'long_term_forecast'
                or self.task_name == 'short_term_forecast'):
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        return None

    @staticmethod
    def physics_loss(y_pred, cycle_indices, alpha=0.002, Q0=1.0):
        y_pred = y_pred.view(-1)
        k = cycle_indices.view(-1).float()
        physics_target = Q0 * torch.exp(-alpha * torch.sqrt(k.clamp(min=0)))
        return F.mse_loss(y_pred, physics_target)


class ResidualMLPBlock(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.ff(self.norm(x))
