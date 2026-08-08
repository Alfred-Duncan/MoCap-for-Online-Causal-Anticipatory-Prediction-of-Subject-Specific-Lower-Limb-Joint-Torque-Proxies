from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, hidden, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, hidden, kernel_size, dilation)
        self.conv2 = CausalConv1d(hidden, hidden, kernel_size, dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(channels, hidden, 1) if channels != hidden else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        y = self.drop(self.act(self.conv1(x)))
        y = self.drop(self.act(self.conv2(y)))
        return y + residual


class PhaseConditionedTCN(nn.Module):
    def __init__(
        self,
        channels: int,
        n_phase: int,
        hidden: int = 128,
        phase_dim: int = 16,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        kernel_size: int = 7,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        blocks = []
        in_ch = channels
        for dilation in dilations:
            blocks.append(TCNBlock(in_ch, hidden, kernel_size, dilation, dropout))
            in_ch = hidden
        self.encoder = nn.Sequential(*blocks)
        self.phase_head = nn.Linear(hidden, n_phase)
        self.phase_embedding = nn.Embedding(n_phase, phase_dim)
        self.torque_head = nn.Sequential(
            nn.Linear(hidden + phase_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor, oracle_phase: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z = self.encoder(x)
        pooled = z[:, :, -1]
        phase_logits = self.phase_head(pooled)
        phase_prob = torch.softmax(phase_logits, dim=-1)
        pred_phase_emb = phase_prob @ self.phase_embedding.weight
        pred_torque = self.torque_head(torch.cat([pooled, pred_phase_emb], dim=-1))
        out = {"phase_logits": phase_logits, "pred_torque": pred_torque}
        if oracle_phase is not None:
            oracle_emb = self.phase_embedding(oracle_phase)
            out["oracle_torque"] = self.torque_head(torch.cat([pooled, oracle_emb], dim=-1))
        return out


class MLPRegressor(nn.Module):
    def __init__(self, channels: int, window_samples: int, hidden: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * window_samples, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor, oracle_phase: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pred = self.net(x)
        return {"pred_torque": pred, "oracle_torque": pred}


class RecurrentRegressor(nn.Module):
    def __init__(self, channels: int, hidden: int = 128, dropout: float = 0.15, kind: str = "lstm") -> None:
        super().__init__()
        rnn_cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn_cls(channels, hidden, num_layers=1, batch_first=True, dropout=0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 4))

    def forward(self, x: torch.Tensor, oracle_phase: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        y, _ = self.rnn(x.transpose(1, 2))
        pred = self.head(y[:, -1])
        return {"pred_torque": pred, "oracle_torque": pred}


class StandardTCN(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        kernel_size: int = 7,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        blocks = []
        in_ch = channels
        for dilation in dilations:
            blocks.append(TCNBlock(in_ch, hidden, kernel_size, dilation, dropout))
            in_ch = hidden
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 4))

    def forward(self, x: torch.Tensor, oracle_phase: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pooled = self.encoder(x)[:, :, -1]
        pred = self.head(pooled)
        return {"pred_torque": pred, "oracle_torque": pred}


class CausalTransformerRegressor(nn.Module):
    def __init__(self, channels: int, hidden: int = 96, dropout: float = 0.15, nhead: int = 4, layers: int = 1) -> None:
        super().__init__()
        hidden = max(nhead, (hidden // nhead) * nhead)
        self.proj = nn.Linear(channels, hidden)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x: torch.Tensor, oracle_phase: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        seq = self.proj(x.transpose(1, 2))
        mask = torch.triu(torch.ones(seq.size(1), seq.size(1), device=seq.device, dtype=torch.bool), diagonal=1)
        y = self.encoder(seq, mask=mask)
        pred = self.head(y[:, -1])
        return {"pred_torque": pred, "oracle_torque": pred}
