"""Time-series classifiers. All models take input of shape (batch, channels, length) and return logits."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FCN(nn.Module):
    """Fully convolutional network (Löffler et al.): 4 conv blocks -> 1x1 conv -> global max pool."""

    def __init__(self, num_classes: int, input_channels: int = 9):
        super().__init__()
        layers, c_in = [], input_channels
        for c_out, k in zip((16, 32, 32, 16), (7, 5, 3, 3)):
            layers += [nn.Conv1d(c_in, c_out, k, padding="same"), nn.BatchNorm1d(c_out), nn.ReLU()]
            c_in = c_out
        layers.append(nn.Conv1d(c_in, num_classes, kernel_size=1))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        return self.pool(self.features(x)).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2  # keeps the sequence length
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu1, self.relu2, self.relu_out = nn.ReLU(), nn.ReLU(), nn.ReLU()
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        out = self.dropout1(self.relu1(self.bn1(self.conv1(x))))
        out = self.dropout2(self.relu2(self.bn2(self.conv2(out))))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu_out(out + residual)


class TCN(nn.Module):
    """Temporal convolutional network: 4 dilated residual blocks (dilation 1, 2, 4, 8) -> max pool -> linear."""

    def __init__(self, num_classes: int, input_channels: int = 9):
        super().__init__()
        self.block1 = ResidualBlock(input_channels, 16, kernel_size=7, dilation=1)
        self.block2 = ResidualBlock(16, 32, kernel_size=5, dilation=2)
        self.block3 = ResidualBlock(32, 32, kernel_size=3, dilation=4)
        self.block4 = ResidualBlock(32, 16, kernel_size=3, dilation=8)
        self.dropout = nn.Dropout(0.2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.dropout(self.block1(x))
        x = self.dropout(self.block2(x))
        x = self.dropout(self.block3(x))
        x = self.block4(x)
        return self.fc(self.pool(x).squeeze(-1))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # (B, L, d_model)
        return x + self.pe[:, : x.size(1)]


class TimeSeriesTransformer(nn.Module):
    """Linear embedding -> positional encoding -> Transformer encoder -> mean pool -> linear."""

    def __init__(self, num_classes: int, input_channels: int = 9, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 3, dim_feedforward: int = 128):
        super().__init__()
        self.d_model = d_model
        self.input_projection = nn.Linear(input_channels, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_projection(x.transpose(1, 2)) * math.sqrt(self.d_model)
        x = self.encoder(self.pos_encoder(x))
        return self.fc(x.mean(dim=1))


class LSTMClassifier(nn.Module):
    """Two-layer LSTM; the last time step's output feeds the classifier."""

    def __init__(self, num_classes: int, input_channels: int = 9, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_channels, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x.transpose(1, 2))
        return self.fc(out[:, -1])


class CNNTransformer(nn.Module):
    """Two conv layers as a local feature extractor, followed by a Transformer encoder."""

    def __init__(self, num_classes: int, input_channels: int = 9, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.cnn_embedding = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(32, d_model, kernel_size=3, padding=1), nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(dropout),
        )
        self.pos_encoder = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.cnn_embedding(x).transpose(1, 2)
        x = self.encoder(self.pos_encoder(x))
        return self.fc(self.dropout(x.mean(dim=1)))


class InceptionModule(nn.Module):
    """Bottleneck -> parallel convs (kernels 3/5/7) + max-pool branch, concatenated."""

    def __init__(self, in_channels: int, out_channels: int, kernel_sizes=(3, 5, 7), bottleneck_channels: int = 32):
        super().__init__()
        self.bottleneck = (nn.Conv1d(in_channels, bottleneck_channels, 1, bias=False)
                           if in_channels > 1 else nn.Identity())
        conv_in = bottleneck_channels if in_channels > 1 else in_channels
        self.convs = nn.ModuleList(
            [nn.Conv1d(conv_in, out_channels, k, padding="same", bias=False) for k in kernel_sizes]
        )
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        n_out = out_channels * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(n_out)
        self.relu = nn.ReLU()

    def forward(self, x):
        z = self.bottleneck(x)
        branches = [conv(z) for conv in self.convs] + [self.conv_pool(self.maxpool(x))]
        return self.relu(self.bn(torch.cat(branches, dim=1)))


class InceptionTime(nn.Module):
    """InceptionTime with shortcut connections every 3 modules, adapted to short (31-step) windows:
    smaller kernels (3/5/7 instead of 10/20/40) and depth 4 instead of 6."""

    def __init__(self, num_classes: int, input_channels: int = 9, out_channels: int = 32, depth: int = 4):
        super().__init__()
        width = out_channels * 4
        self.modules_ = nn.ModuleList(
            [InceptionModule(input_channels if i == 0 else width, out_channels) for i in range(depth)]
        )
        self.shortcuts = nn.ModuleDict({
            str(i): nn.Sequential(nn.Conv1d(input_channels if i == 2 else width, width, 1, bias=False),
                                  nn.BatchNorm1d(width), nn.ReLU())
            for i in range(depth) if i % 3 == 2
        })
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        res = x
        for i, module in enumerate(self.modules_):
            x = module(x)
            if str(i) in self.shortcuts:
                x = x + self.shortcuts[str(i)](res)
                res = x
        return self.fc(self.pool(x).squeeze(-1))


class SelfAttention(nn.Module):
    """Multi-head self-attention. Informer uses ProbSparse attention to cut the O(L^2) cost on long
    sequences; for 31-step windows full attention is cheap, so it is used here."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.q, self.k, self.v = (nn.Linear(d_model, d_model) for _ in range(3))
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        split = lambda t: t.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d_k), dim=-1)
        return self.out((attn @ v).transpose(1, 2).reshape(B, L, D))


class DistillingLayer(nn.Module):
    """Informer's distilling step: conv + ELU + strided max-pool, halving the sequence length."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(channels, channels, 3, padding=1), nn.BatchNorm1d(channels), nn.ELU(),
                                 nn.MaxPool1d(kernel_size=3, stride=2, padding=1))

    def forward(self, x):  # (B, L, C)
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.attention = SelfAttention(d_model, n_heads)
        self.ff = nn.Sequential(nn.Conv1d(d_model, dim_feedforward, 1), nn.GELU(), nn.Dropout(dropout),
                                nn.Conv1d(dim_feedforward, d_model, 1))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attention(x)))
        return self.norm2(x + self.dropout(self.ff(x.transpose(1, 2)).transpose(1, 2)))


class InformerClassifier(nn.Module):
    """Informer-style encoder for classification: [encoder layer -> distilling] x N -> mean pool -> linear."""

    def __init__(self, num_classes: int, input_channels: int = 9, d_model: int = 72, n_heads: int = 4,
                 e_layers: int = 2):
        super().__init__()
        self.input_projection = nn.Linear(input_channels, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([InformerEncoderLayer(d_model, n_heads) for _ in range(e_layers)])
        self.distills = nn.ModuleList(
            [DistillingLayer(d_model) if i < e_layers - 1 else nn.Identity() for i in range(e_layers)]
        )
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.pos_encoder(self.input_projection(x.transpose(1, 2)))
        for layer, distill in zip(self.layers, self.distills):
            x = distill(layer(x))
        return self.fc(x.mean(dim=1))


MODELS = {
    "FCN": FCN,
    "TCN": TCN,
    "LSTM": LSTMClassifier,
    "Transformer": TimeSeriesTransformer,
    "CNN-Transformer": CNNTransformer,
    "InceptionTime": InceptionTime,
    "Informer": InformerClassifier,
}


def build_model(name: str, num_classes: int, input_channels: int) -> nn.Module:
    return MODELS[name](num_classes=num_classes, input_channels=input_channels)
