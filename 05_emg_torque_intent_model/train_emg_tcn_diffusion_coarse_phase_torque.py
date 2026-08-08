from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent


def find_data_root() -> Path:
    candidates = [
        ROOT,
        ROOT.parent / "电信号",
        ROOT.parent.parent / "电信号",
        ROOT.parent.parent.parent / "电信号",
    ]
    for candidate in candidates:
        if (candidate / "cleaned_pcm_export").exists():
            return candidate
    return ROOT


DATA_ROOT = find_data_root()
PROJECT_ROOT = DATA_ROOT.parent
DEFAULT_PCM_DIR = DATA_ROOT / "cleaned_pcm_export"
DEFAULT_TORQUE_CSV = (
    PROJECT_ROOT
    / "sam2_workflow"
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
    / "approx_3d_right_leg_true3d_lagrange_jtf_torque.csv"
)
DEFAULT_SEGMENT_CSV = (
    PROJECT_ROOT
    / "sam2_workflow"
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
    / "foot_activity_motion_segments_marked_kmh.csv"
)
TORQUE_COLS = [
    "tau_physio_hip_yaw_R_Nm_kg",
    "tau_physio_hip_pitch_R_Nm_kg",
    "tau_physio_knee_pitch_R_Nm_kg",
    "tau_physio_ankle_pitch_R_Nm_kg",
]
PHASE_CONDITION_COLS = ["stance_R", "rear_contact_R", "fore_contact_R", "stance_phase_R"]
COARSE_PHASES = [
    "stand",
    "speed_up_walk",
    "fast_jog",
    "slow_down_walk",
    "cross_step",
    "small_jump",
    "squat",
    "backward",
]


@dataclass
class Window:
    start: int
    end: int
    center: int
    target_center: int
    next_center: int
    future_centers: np.ndarray
    coarse_id: int
    next_coarse_id: int
    fine_id: int
    next_fine_id: int
    torque: np.ndarray
    next_torque: np.ndarray
    future_torque: np.ndarray
    split: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float32, copy=True)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(values.astype(np.float32), kernel, mode="same")


def load_pcm_channels(pcm_dir: Path) -> tuple[np.ndarray, list[str]]:
    files = sorted(p for p in pcm_dir.glob("*.pcm") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .pcm files found in {pcm_dir}")
    channels = [np.fromfile(path, dtype=np.float64).astype(np.float32) for path in files]
    names = [path.stem for path in files]
    n = min(ch.size for ch in channels)
    return np.stack([ch[:n] for ch in channels], axis=0), names


def build_emg_features(
    raw: np.ndarray,
    names: list[str],
    fs: int,
    envelope_ms: int,
    rms_ms: int,
    include_slope: bool,
    include_bilateral: bool,
) -> tuple[np.ndarray, list[str]]:
    env_win = max(1, int(round(envelope_ms / 1000 * fs)))
    rms_win = max(1, int(round(rms_ms / 1000 * fs)))
    abs_raw = np.abs(raw)
    envelope = np.stack([moving_average(ch, env_win) for ch in abs_raw], axis=0)
    rms = np.stack([np.sqrt(moving_average(ch * ch, rms_win) + 1e-12) for ch in raw], axis=0)
    blocks = [raw.astype(np.float32), abs_raw.astype(np.float32), envelope.astype(np.float32), rms.astype(np.float32)]
    feature_names = []
    for prefix in ["raw", "rectified", f"envelope_{envelope_ms}ms", f"rms_{rms_ms}ms"]:
        feature_names.extend([f"{name}__{prefix}" for name in names])

    if include_slope:
        blocks.extend([np.gradient(envelope, axis=1).astype(np.float32), np.gradient(rms, axis=1).astype(np.float32)])
        for prefix in ["envelope_slope", "rms_slope"]:
            feature_names.extend([f"{name}__{prefix}" for name in names])

    if include_bilateral and raw.shape[0] >= 4:
        eps = 1e-6
        right_env = envelope[0] + envelope[1]
        left_env = envelope[2] + envelope[3]
        right_rms = rms[0] + rms[1]
        left_rms = rms[2] + rms[3]
        bilateral = np.stack(
            [
                envelope[0] - envelope[2],
                envelope[1] - envelope[3],
                right_env - left_env,
                (right_env - left_env) / (right_env + left_env + eps),
                rms[0] - rms[2],
                rms[1] - rms[3],
                right_rms - left_rms,
                (right_rms - left_rms) / (right_rms + left_rms + eps),
            ],
            axis=0,
        ).astype(np.float32)
        blocks.append(bilateral)
        feature_names.extend(
            [
                "env_right_gastro_minus_left_gastro",
                "env_right_peroneus_minus_left_peroneus",
                "env_right_total_minus_left_total",
                "env_right_left_ratio",
                "rms_right_gastro_minus_left_gastro",
                "rms_right_peroneus_minus_left_peroneus",
                "rms_right_total_minus_left_total",
                "rms_right_left_ratio",
            ]
        )
    return np.concatenate(blocks, axis=0).astype(np.float32), feature_names


def sample_frames(n: int, kin_start_frame: int, kin_fps: float, emg_fs: int) -> np.ndarray:
    return kin_start_frame + np.arange(n, dtype=np.float32) * (kin_fps / emg_fs)


def load_torque(torque_csv: Path, n: int, emg_fs: int, kin_fps: float, kin_start_frame: int, smooth_frames: int) -> np.ndarray:
    df = pd.read_csv(torque_csv, encoding="utf-8-sig")
    frame_torque = df[TORQUE_COLS].to_numpy(np.float32)
    if smooth_frames > 1:
        frame_torque = np.stack([moving_average(frame_torque[:, i], smooth_frames) for i in range(4)], axis=1)
    frames = np.arange(len(frame_torque), dtype=np.float32)
    sf = sample_frames(n, kin_start_frame, kin_fps, emg_fs)
    return np.stack([np.interp(sf, frames, frame_torque[:, i]) for i in range(4)], axis=1).astype(np.float32)


def load_phase_conditions(torque_csv: Path, n: int, emg_fs: int, kin_fps: float, kin_start_frame: int) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(torque_csv, encoding="utf-8-sig")
    frames = np.arange(len(df), dtype=np.float32)
    sf = sample_frames(n, kin_start_frame, kin_fps, emg_fs)
    aligned = []
    names = []
    for col in PHASE_CONDITION_COLS:
        values = pd.to_numeric(df[col], errors="coerce").interpolate(limit_direction="both").to_numpy(np.float32)
        aligned.append(np.interp(sf, frames, values).astype(np.float32))
        names.append(f"condition__{col}")
    phase = np.clip(aligned[-1], 0.0, 1.0)
    aligned.append(np.sin(2 * np.pi * phase).astype(np.float32))
    aligned.append(np.cos(2 * np.pi * phase).astype(np.float32))
    names.extend(["condition__stance_phase_sin", "condition__stance_phase_cos"])
    return np.stack(aligned, axis=0).astype(np.float32), names


def to_coarse_phase(phase: str) -> str:
    base = phase.split(" @ ", 1)[0]
    if base == "initial_stand":
        return "stand"
    if base == "speed_up_walk":
        return "speed_up_walk"
    if base == "fast_jog_or_jump":
        return "fast_jog"
    if base == "slow_down_walk":
        return "slow_down_walk"
    if base == "slow_down_cross_step":
        return "cross_step"
    if base == "small_jump":
        return "small_jump"
    if base == "squat_to_stand":
        return "squat"
    if base == "short_backward_walk":
        return "backward"
    return base


def load_phase_labels(segment_csv: Path, n: int) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    segments = pd.read_csv(segment_csv, encoding="utf-8-sig")
    fine_names = segments["phase"].astype(str).tolist()
    fine_to_id = {name: i for i, name in enumerate(fine_names)}
    coarse_to_id = {name: i for i, name in enumerate(COARSE_PHASES)}
    fine = np.full(n, -1, dtype=np.int64)
    coarse = np.full(n, -1, dtype=np.int64)
    for _, row in segments.iterrows():
        start = max(0, int(row["emg_start_sample"]))
        end = min(n - 1, int(row["emg_end_sample"]))
        phase = str(row["phase"])
        coarse_name = to_coarse_phase(phase)
        if coarse_name not in coarse_to_id:
            raise ValueError(f"Unknown coarse phase: {coarse_name}")
        fine[start : end + 1] = fine_to_id[phase]
        coarse[start : end + 1] = coarse_to_id[coarse_name]
    if np.any(fine < 0) or np.any(coarse < 0):
        raise ValueError("Some samples do not have phase labels.")
    return fine, coarse, fine_to_id, coarse_to_id


def split_for_center(center: int, block_samples: int) -> str:
    mod = (center // block_samples) % 5
    if mod == 2:
        return "val"
    if mod == 4:
        return "test"
    return "train"


def build_windows(
    n: int,
    torque: np.ndarray,
    fine_labels: np.ndarray,
    coarse_labels: np.ndarray,
    window_samples: int,
    stride_samples: int,
    next_samples: int,
    delay_samples: int,
    future_steps: int,
    future_hop_samples: int,
    split_block_samples: int,
) -> list[Window]:
    half = window_samples // 2
    windows = []
    max_future = delay_samples + max(next_samples, future_steps * future_hop_samples)
    for center in range(half, n - half - max_future, stride_samples):
        start = center - half
        target = center + delay_samples
        nxt = target + next_samples
        future_centers = target + np.arange(1, future_steps + 1, dtype=np.int64) * future_hop_samples
        windows.append(
            Window(
                start=start,
                end=start + window_samples,
                center=center,
                target_center=target,
                next_center=nxt,
                future_centers=future_centers,
                coarse_id=int(coarse_labels[target]),
                next_coarse_id=int(coarse_labels[nxt]),
                fine_id=int(fine_labels[target]),
                next_fine_id=int(fine_labels[nxt]),
                torque=torque[target],
                next_torque=torque[nxt],
                future_torque=torque[future_centers],
                split=split_for_center(center, split_block_samples),
            )
        )
    return windows


class CoarsePhaseTorqueDataset(Dataset):
    def __init__(
        self,
        signals: np.ndarray,
        windows: list[Window],
        signal_mean: np.ndarray,
        signal_std: np.ndarray,
        torque_mean: np.ndarray,
        torque_std: np.ndarray,
        diffusion_steps: int,
        augment: bool,
        noise_std: float,
    ) -> None:
        self.signals = signals
        self.windows = windows
        self.signal_mean = signal_mean.astype(np.float32)
        self.signal_std = signal_std.astype(np.float32)
        self.torque_mean = torque_mean.astype(np.float32)
        self.torque_std = torque_std.astype(np.float32)
        self.diffusion_steps = diffusion_steps
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.windows)

    def norm_torque(self, x: np.ndarray) -> np.ndarray:
        return (x - self.torque_mean) / self.torque_std

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.windows[idx]
        x = self.signals[:, item.start : item.end].astype(np.float32)
        x = (x - self.signal_mean[:, None]) / self.signal_std[:, None]
        if self.augment:
            scale = np.random.uniform(0.95, 1.05, size=(x.shape[0], 1)).astype(np.float32)
            x = x * scale + np.random.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
        future = self.norm_torque(item.future_torque).astype(np.float32)
        diff_t = np.random.randint(0, self.diffusion_steps)
        alpha_bar = np.cos((diff_t / max(1, self.diffusion_steps - 1)) * np.pi / 2.0) ** 2
        alpha_bar = np.float32(np.clip(alpha_bar, 1e-4, 0.9999))
        noise = np.random.normal(size=future.shape).astype(np.float32)
        noisy_future = np.sqrt(alpha_bar) * future + np.sqrt(1.0 - alpha_bar) * noise
        return {
            "x": torch.from_numpy(x),
            "coarse": torch.tensor(item.coarse_id, dtype=torch.long),
            "next_coarse": torch.tensor(item.next_coarse_id, dtype=torch.long),
            "fine": torch.tensor(item.fine_id, dtype=torch.long),
            "next_fine": torch.tensor(item.next_fine_id, dtype=torch.long),
            "torque": torch.from_numpy(self.norm_torque(item.torque).astype(np.float32)),
            "next_torque": torch.from_numpy(self.norm_torque(item.next_torque).astype(np.float32)),
            "future_torque": torch.from_numpy(future),
            "noisy_future": torch.from_numpy(noisy_future.astype(np.float32)),
            "future_noise": torch.from_numpy(noise),
            "diff_t": torch.tensor(diff_t, dtype=torch.long),
            "torque_raw": torch.from_numpy(item.torque.astype(np.float32)),
            "next_torque_raw": torch.from_numpy(item.next_torque.astype(np.float32)),
            "center": torch.tensor(item.center, dtype=torch.long),
            "target_center": torch.tensor(item.target_center, dtype=torch.long),
            "next_center": torch.tensor(item.next_center, dtype=torch.long),
        }


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.trim = pad
        self.norm = nn.GroupNorm(1, out_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.trim:
            y = y[:, :, : -self.trim]
        return self.drop(torch.nn.functional.gelu(self.norm(y)))


class TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel_size, dilation, dropout),
            CausalConv1d(out_ch, out_ch, kernel_size, dilation, dropout),
        )
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.down(x)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -np.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half - 1)
        )
        emb = torch.cat([torch.sin(t[:, None].float() * freqs[None]), torch.cos(t[:, None].float() * freqs[None])], dim=-1)
        if self.dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class CoarsePhaseTorqueTCN(nn.Module):
    def __init__(
        self,
        channels: int,
        n_coarse: int,
        hidden: int,
        coarse_dim: int,
        dilations: list[int],
        kernel_size: int,
        dropout: float,
        future_steps: int,
    ) -> None:
        super().__init__()
        blocks = []
        in_ch = channels
        for dilation in dilations:
            blocks.append(TCNBlock(in_ch, hidden, kernel_size, dilation, dropout))
            in_ch = hidden
        self.encoder = nn.Sequential(*blocks)
        self.shared = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.future_steps = future_steps
        self.coarse_head = nn.Linear(hidden, n_coarse)
        self.next_coarse_head = nn.Linear(hidden, n_coarse)
        self.coarse_embedding = nn.Embedding(n_coarse, coarse_dim)
        joint_hidden = max(32, hidden // 2)
        self.torque_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden + coarse_dim, joint_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(joint_hidden, 1))
                for _ in range(4)
            ]
        )
        self.next_torque_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden + coarse_dim, joint_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(joint_hidden, 1))
                for _ in range(4)
            ]
        )
        self.time_embed = nn.Sequential(SinusoidalTimeEmbedding(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.future_proj = nn.Linear(future_steps * 4, hidden)
        self.diff_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, future_steps * 4),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.shared(h[:, :, -1])

    def torque_from_coarse(self, h: torch.Tensor, coarse: torch.Tensor, next_coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hc = torch.cat([h, self.coarse_embedding(coarse)], dim=1)
        hn = torch.cat([h, self.coarse_embedding(next_coarse)], dim=1)
        torque = torch.cat([head(hc) for head in self.torque_heads], dim=1)
        next_torque = torch.cat([head(hn) for head in self.next_torque_heads], dim=1)
        return torque, next_torque

    def forward(
        self,
        x: torch.Tensor,
        coarse: torch.Tensor | None = None,
        next_coarse: torch.Tensor | None = None,
        noisy_future: torch.Tensor | None = None,
        diff_t: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encode(x)
        coarse_logits = self.coarse_head(h)
        next_coarse_logits = self.next_coarse_head(h)
        pred_coarse = coarse_logits.argmax(dim=1)
        pred_next_coarse = next_coarse_logits.argmax(dim=1)
        use_coarse = pred_coarse if coarse is None else coarse
        use_next = pred_next_coarse if next_coarse is None else next_coarse
        oracle_torque, oracle_next = self.torque_from_coarse(h, use_coarse, use_next)
        pred_torque, pred_next = self.torque_from_coarse(h, pred_coarse, pred_next_coarse)
        if noisy_future is None:
            noisy_future = torch.zeros((x.shape[0], self.future_steps, 4), dtype=h.dtype, device=x.device)
        if diff_t is None:
            diff_t = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        time_h = self.time_embed(diff_t)
        future_h = self.future_proj(noisy_future.flatten(1))
        pred_noise = self.diff_head(torch.cat([h, time_h, future_h], dim=1)).reshape(-1, self.future_steps, 4)
        return {
            "coarse_logits": coarse_logits,
            "next_coarse_logits": next_coarse_logits,
            "torque": oracle_torque,
            "next_torque": oracle_next,
            "predphase_torque": pred_torque,
            "predphase_next_torque": pred_next,
            "future_noise": pred_noise,
        }


def weighted_smooth_l1(pred: torch.Tensor, target: torch.Tensor, joint_weights: torch.Tensor, peak_weight: float) -> torch.Tensor:
    base = nn.functional.smooth_l1_loss(pred, target, reduction="none")
    peak = 1.0 + peak_weight * target.abs().clamp(max=3.0)
    return (base * peak * joint_weights[None]).mean()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    phase_loss_weight: float,
    joint_weights: torch.Tensor,
    peak_weight: float,
    diffusion_weight: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    total = 0.0
    n = 0
    coarse_correct = 0
    next_coarse_correct = 0
    oracle_abs = []
    pred_abs = []
    oracle_next_abs = []
    pred_next_abs = []
    for batch in loader:
        x = batch["x"].to(device)
        coarse = batch["coarse"].to(device)
        next_coarse = batch["next_coarse"].to(device)
        torque = batch["torque"].to(device)
        next_torque = batch["next_torque"].to(device)
        noisy_future = batch["noisy_future"].to(device)
        future_noise = batch["future_noise"].to(device)
        diff_t = batch["diff_t"].to(device)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x, coarse, next_coarse, noisy_future, diff_t)
                loss = phase_loss_weight * (ce(out["coarse_logits"], coarse) + ce(out["next_coarse_logits"], next_coarse))
                loss = loss + weighted_smooth_l1(out["torque"], torque, joint_weights, peak_weight)
                loss = loss + weighted_smooth_l1(out["next_torque"], next_torque, joint_weights, peak_weight)
                loss = loss + diffusion_weight * mse(out["future_noise"], future_noise)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        bs = x.shape[0]
        total += float(loss.detach().cpu()) * bs
        n += bs
        coarse_correct += int((out["coarse_logits"].argmax(dim=1) == coarse).sum().detach().cpu())
        next_coarse_correct += int((out["next_coarse_logits"].argmax(dim=1) == next_coarse).sum().detach().cpu())
        oracle_abs.append(torch.abs(out["torque"] - torque).detach().cpu().numpy())
        oracle_next_abs.append(torch.abs(out["next_torque"] - next_torque).detach().cpu().numpy())
        pred_abs.append(torch.abs(out["predphase_torque"] - torque).detach().cpu().numpy())
        pred_next_abs.append(torch.abs(out["predphase_next_torque"] - next_torque).detach().cpu().numpy())
    return {
        "loss": total / max(1, n),
        "coarse_acc": coarse_correct / max(1, n),
        "next_coarse_acc": next_coarse_correct / max(1, n),
        "oracle_current_norm_mae": float(np.concatenate(oracle_abs).mean()),
        "oracle_next_norm_mae": float(np.concatenate(oracle_next_abs).mean()),
        "pred_current_norm_mae": float(np.concatenate(pred_abs).mean()),
        "pred_next_norm_mae": float(np.concatenate(pred_next_abs).mean()),
    }


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    dataset: CoarsePhaseTorqueDataset,
    id_to_coarse: dict[int, str],
    id_to_fine: dict[int, str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> pd.DataFrame:
    model.eval()
    rows = []
    mean = dataset.torque_mean
    std = dataset.torque_std
    for batch in loader:
        x = batch["x"].to(device)
        coarse = batch["coarse"].to(device)
        next_coarse = batch["next_coarse"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x, coarse, next_coarse)
        coarse_pred = out["coarse_logits"].argmax(dim=1).cpu().numpy()
        next_coarse_pred = out["next_coarse_logits"].argmax(dim=1).cpu().numpy()
        oracle = out["torque"].float().cpu().numpy() * std + mean
        oracle_next = out["next_torque"].float().cpu().numpy() * std + mean
        pred = out["predphase_torque"].float().cpu().numpy() * std + mean
        pred_next = out["predphase_next_torque"].float().cpu().numpy() * std + mean
        true = batch["torque_raw"].numpy()
        next_true = batch["next_torque_raw"].numpy()
        coarse_true = batch["coarse"].numpy()
        next_coarse_true = batch["next_coarse"].numpy()
        fine_true = batch["fine"].numpy()
        next_fine_true = batch["next_fine"].numpy()
        for i in range(len(coarse_true)):
            row = {
                "center_sample": int(batch["center"][i]),
                "target_center_sample": int(batch["target_center"][i]),
                "next_center_sample": int(batch["next_center"][i]),
                "coarse_true": int(coarse_true[i]),
                "coarse_pred": int(coarse_pred[i]),
                "coarse_true_name": id_to_coarse[int(coarse_true[i])],
                "coarse_pred_name": id_to_coarse[int(coarse_pred[i])],
                "next_coarse_true": int(next_coarse_true[i]),
                "next_coarse_pred": int(next_coarse_pred[i]),
                "next_coarse_true_name": id_to_coarse[int(next_coarse_true[i])],
                "next_coarse_pred_name": id_to_coarse[int(next_coarse_pred[i])],
                "fine_true": int(fine_true[i]),
                "fine_true_name": id_to_fine[int(fine_true[i])],
                "next_fine_true": int(next_fine_true[i]),
                "next_fine_true_name": id_to_fine[int(next_fine_true[i])],
            }
            for j, name in enumerate(TORQUE_COLS):
                short = name.replace("tau_physio_", "").replace("_R_Nm_kg", "")
                row[f"{short}_true"] = float(true[i, j])
                row[f"oracle_{short}_pred"] = float(oracle[i, j])
                row[f"predphase_{short}_pred"] = float(pred[i, j])
                row[f"next_{short}_true"] = float(next_true[i, j])
                row[f"oracle_next_{short}_pred"] = float(oracle_next[i, j])
                row[f"predphase_next_{short}_pred"] = float(pred_next[i, j])
            rows.append(row)
    return pd.DataFrame(rows)


def metrics_from_predictions(pred: pd.DataFrame, id_to_coarse: dict[int, str]) -> dict[str, object]:
    metrics: dict[str, object] = {
        "coarse_accuracy": float(accuracy_score(pred["coarse_true"], pred["coarse_pred"])),
        "next_coarse_accuracy": float(accuracy_score(pred["next_coarse_true"], pred["next_coarse_pred"])),
        "coarse_report": classification_report(
            pred["coarse_true"],
            pred["coarse_pred"],
            labels=list(id_to_coarse.keys()),
            target_names=[id_to_coarse[i] for i in id_to_coarse.keys()],
            output_dict=True,
            zero_division=0,
        ),
    }
    for prefix in ["oracle", "predphase"]:
        current = []
        nxt = []
        for name in TORQUE_COLS:
            short = name.replace("tau_physio_", "").replace("_R_Nm_kg", "")
            cur = float(mean_absolute_error(pred[f"{short}_true"], pred[f"{prefix}_{short}_pred"]))
            nx = float(mean_absolute_error(pred[f"next_{short}_true"], pred[f"{prefix}_next_{short}_pred"]))
            metrics[f"{prefix}_{short}_mae"] = cur
            metrics[f"{prefix}_next_{short}_mae"] = nx
            current.append(cur)
            nxt.append(nx)
        metrics[f"{prefix}_mean_current_torque_mae"] = float(np.mean(current))
        metrics[f"{prefix}_mean_next_torque_mae"] = float(np.mean(nxt))
    return metrics


def parse_joint_weights(text: str) -> list[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(values) != 4:
        raise ValueError("--joint-loss-weights must contain four comma-separated values.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one TCN model: coarse phase classifier + coarse-phase-embedding torque regressor.")
    parser.add_argument("--pcm-dir", type=Path, default=DEFAULT_PCM_DIR)
    parser.add_argument("--torque-csv", type=Path, default=DEFAULT_TORQUE_CSV)
    parser.add_argument("--segment-csv", type=Path, default=DEFAULT_SEGMENT_CSV)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "emg_tcn_diffusion_coarse_phase_torque")
    parser.add_argument("--emg-fs", type=int, default=1000)
    parser.add_argument("--kin-fps", type=float, default=60.0)
    parser.add_argument("--kin-start-frame", type=int, default=493)
    parser.add_argument("--overlap-samples", type=int, default=306450)
    parser.add_argument("--window-ms", type=int, default=500)
    parser.add_argument("--stride-ms", type=int, default=50)
    parser.add_argument("--next-ms", type=int, default=100)
    parser.add_argument("--torque-delay-ms", type=int, default=50)
    parser.add_argument("--split-block-sec", type=float, default=10.0)
    parser.add_argument("--torque-smooth-frames", type=int, default=21)
    parser.add_argument("--envelope-ms", type=int, default=50)
    parser.add_argument("--rms-ms", type=int, default=50)
    parser.add_argument("--no-slope", action="store_true")
    parser.add_argument("--no-bilateral", action="store_true")
    parser.add_argument("--no-phase-condition", action="store_true")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--coarse-dim", type=int, default=16)
    parser.add_argument("--dilations", default="1,2,4,8,16")
    parser.add_argument("--kernel-size", type=int, default=7)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--phase-loss-weight", type=float, default=0.25)
    parser.add_argument("--joint-loss-weights", default="1.0,1.2,1.2,1.6")
    parser.add_argument("--peak-weight", type=float, default=0.5)
    parser.add_argument("--future-steps", type=int, default=5)
    parser.add_argument("--future-hop-ms", type=int, default=50)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--diffusion-weight", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw, channel_names = load_pcm_channels(args.pcm_dir)
    n = min(raw.shape[1], args.overlap_samples)
    raw = raw[:, :n]
    signals, feature_names = build_emg_features(
        raw,
        channel_names,
        args.emg_fs,
        args.envelope_ms,
        args.rms_ms,
        include_slope=not args.no_slope,
        include_bilateral=not args.no_bilateral,
    )
    torque = load_torque(args.torque_csv, n, args.emg_fs, args.kin_fps, args.kin_start_frame, args.torque_smooth_frames)
    fine_labels, coarse_labels, fine_to_id, coarse_to_id = load_phase_labels(args.segment_csv, n)
    if not args.no_phase_condition:
        phase_cond, phase_cond_names = load_phase_conditions(args.torque_csv, n, args.emg_fs, args.kin_fps, args.kin_start_frame)
        signals = np.concatenate([signals, phase_cond], axis=0).astype(np.float32)
        feature_names.extend(phase_cond_names)

    window_samples = int(round(args.window_ms / 1000 * args.emg_fs))
    stride_samples = int(round(args.stride_ms / 1000 * args.emg_fs))
    next_samples = int(round(args.next_ms / 1000 * args.emg_fs))
    delay_samples = int(round(args.torque_delay_ms / 1000 * args.emg_fs))
    future_hop_samples = int(round(args.future_hop_ms / 1000 * args.emg_fs))
    split_block_samples = int(round(args.split_block_sec * args.emg_fs))
    windows = build_windows(
        n,
        torque,
        fine_labels,
        coarse_labels,
        window_samples,
        stride_samples,
        next_samples,
        delay_samples,
        args.future_steps,
        future_hop_samples,
        split_block_samples,
    )
    split_windows = {s: [w for w in windows if w.split == s] for s in ["train", "val", "test"]}

    train_windows = split_windows["train"]
    train_slices = np.concatenate([signals[:, w.start : w.end] for w in train_windows], axis=1)
    signal_mean = train_slices.mean(axis=1).astype(np.float32)
    signal_std = train_slices.std(axis=1).astype(np.float32)
    signal_std[signal_std < 1e-6] = 1.0
    train_torque = np.concatenate([np.stack([w.torque for w in train_windows]), np.stack([w.next_torque for w in train_windows])], axis=0)
    torque_mean = train_torque.mean(axis=0).astype(np.float32)
    torque_std = train_torque.std(axis=0).astype(np.float32)
    torque_std[torque_std < 1e-6] = 1.0

    datasets = {
        s: CoarsePhaseTorqueDataset(
            signals,
            ws,
            signal_mean,
            signal_std,
            torque_mean,
            torque_std,
            args.diffusion_steps,
            augment=(s == "train"),
            noise_std=args.noise_std,
        )
        for s, ws in split_windows.items()
        if ws
    }
    loaders = {
        s: DataLoader(ds, batch_size=args.batch_size, shuffle=(s == "train"), num_workers=0, pin_memory=torch.cuda.is_available())
        for s, ds in datasets.items()
    }
    eval_loaders = {
        s: DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
        for s, ds in datasets.items()
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    joint_weights = torch.tensor(parse_joint_weights(args.joint_loss_weights), dtype=torch.float32, device=device)
    dilations = [int(x) for x in args.dilations.split(",") if x.strip()]
    model = CoarsePhaseTorqueTCN(
        channels=signals.shape[0],
        n_coarse=len(coarse_to_id),
        hidden=args.hidden,
        coarse_dim=args.coarse_dim,
        dilations=dilations,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        future_steps=args.future_steps,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    id_to_coarse = {idx: name for name, idx in coarse_to_id.items()}
    id_to_fine = {idx: name for name, idx in fine_to_id.items()}
    metadata = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": str(device),
        "use_amp": use_amp,
        "feature_names": feature_names,
        "torque_cols": TORQUE_COLS,
        "coarse_to_id": coarse_to_id,
        "fine_to_id": fine_to_id,
        "signal_mean": signal_mean.tolist(),
        "signal_std": signal_std.tolist(),
        "torque_mean": torque_mean.tolist(),
        "torque_std": torque_std.tolist(),
        "split_counts": {k: len(v) for k, v in split_windows.items()},
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    best_score = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            args.phase_loss_weight,
            joint_weights,
            args.peak_weight,
            args.diffusion_weight,
            use_amp,
            amp_dtype,
        )
        val_metrics = run_epoch(
            model,
            loaders["val"],
            None,
            device,
            args.phase_loss_weight,
            joint_weights,
            args.peak_weight,
            args.diffusion_weight,
            use_amp,
            amp_dtype,
        )
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        score = val_metrics["pred_next_norm_mae"] + 0.15 * (1.0 - val_metrics["coarse_acc"])
        if score < best_score:
            best_score = score
            torch.save(model.state_dict(), args.output_dir / "best_emg_tcn_diffusion_coarse_phase_torque.pt")
        print(
            f"epoch {epoch:03d} train_loss={train_metrics['loss']:.4f} "
            f"val_coarse={val_metrics['coarse_acc']:.3f} val_next_coarse={val_metrics['next_coarse_acc']:.3f} "
            f"val_oracle_next={val_metrics['oracle_next_norm_mae']:.3f} val_pred_next={val_metrics['pred_next_norm_mae']:.3f}"
        )

    pd.DataFrame(history).to_csv(args.output_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    model.load_state_dict(torch.load(args.output_dir / "best_emg_tcn_diffusion_coarse_phase_torque.pt", map_location=device))
    reports = {}
    for split, loader in eval_loaders.items():
        pred = collect_predictions(model, loader, datasets[split], id_to_coarse, id_to_fine, device, use_amp, amp_dtype)
        pred.to_csv(args.output_dir / f"{split}_predictions.csv", index=False, encoding="utf-8-sig")
        reports[split] = metrics_from_predictions(pred, id_to_coarse)
    (args.output_dir / "metrics.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved run to: {args.output_dir}")
    for split, metrics in reports.items():
        print(
            split,
            {
                "coarse_acc": round(float(metrics["coarse_accuracy"]), 4),
                "oracle_next": round(float(metrics["oracle_mean_next_torque_mae"]), 5),
                "predphase_next": round(float(metrics["predphase_mean_next_torque_mae"]), 5),
            },
        )


if __name__ == "__main__":
    main()
