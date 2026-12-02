"""D038 (X1A): tăng cường cắt khoảng lặng và cộng nền nhiễu trên waveform gốc trước crop khi train."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

FRAME_LEN = 400
FRAME_HOP = 160
ENERGY_EPS = 1e-12
P_TRIM = 0.5
P_NOISE = 0.5
TRIM_DB_RANGE = (30.0, 50.0)
NOISE_LEVEL_DB_RANGE = (40.0, 60.0)

X1A_PARAMETERS: dict[str, Any] = {
    "p_trim": P_TRIM,
    "p_noise": P_NOISE,
    "frame": FRAME_LEN,
    "hop": FRAME_HOP,
    "trim_db_range": TRIM_DB_RANGE,
    "noise_level_db_range": NOISE_LEVEL_DB_RANGE,
    "noise": "white_gaussian",
    "stage": "full_waveform_after_peak_before_crop_then_repeak",
    "decision": "D038",
}


def frame_energy_db(waveform: torch.Tensor | np.ndarray) -> np.ndarray:
    """Tính năng lượng dB từng khung 400 mẫu, bước 160 mẫu theo đúng trim_edges của SC-02."""
    raw = (
        waveform.detach().cpu().numpy()
        if isinstance(waveform, torch.Tensor)
        else np.asarray(waveform)
    )
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not bool(np.isfinite(x).all()):
        raise ValueError("Waveform X1A phải là mảng 1D hữu hạn khác rỗng.")
    if x.size >= FRAME_LEN:
        frames = np.lib.stride_tricks.sliding_window_view(x, FRAME_LEN)[::FRAME_HOP]
        mean_sq = np.mean(frames * frames, axis=1)
    else:
        mean_sq = np.array([float(np.mean(x * x))], dtype=np.float64)
    return 10.0 * np.log10(mean_sq + ENERGY_EPS)


def x1a_rng(seed: int, epoch: int, source_index: int) -> np.random.Generator:
    """Tạo bộ sinh ngẫu nhiên tất định cho X1A từ (seed, epoch, source_index)."""
    if seed < 0 or epoch < 0 or source_index < 0:
        raise ValueError("seed, epoch và source_index của X1A phải không âm.")
    material = f"x1a:{seed}:{epoch}:{source_index}".encode("ascii")
    seed_int = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return np.random.default_rng(seed_int)


def apply_x1a(
    waveform: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Áp tăng cường X1A (cắt khoảng lặng và/hoặc cộng nhiễu trắng) lên waveform 1D float32."""
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("Waveform X1A phải là torch.Tensor.")
    if waveform.ndim != 1 or waveform.numel() == 0:
        raise ValueError("Waveform X1A phải là tensor 1D khác rỗng.")
    if waveform.dtype != torch.float32:
        raise ValueError("Waveform X1A phải có dtype float32.")
    if not bool(torch.isfinite(waveform).all()):
        raise ValueError("Waveform X1A chứa giá trị không hữu hạn.")

    # Luôn rút đủ 4 số ngẫu nhiên theo thứ tự cố định để dòng ngẫu nhiên ổn định.
    u_trim = float(rng.random())
    trim_db = float(rng.uniform(TRIM_DB_RANGE[0], TRIM_DB_RANGE[1]))
    u_noise = float(rng.random())
    noise_db = float(rng.uniform(NOISE_LEVEL_DB_RANGE[0], NOISE_LEVEL_DB_RANGE[1]))

    current = waveform
    original_len = int(current.numel())
    applied_trim = False
    trimmed_samples = 0

    if u_trim < P_TRIM:
        energies_db = frame_energy_db(current)
        max_energy_db = float(np.max(energies_db))
        silent = energies_db < (max_energy_db - trim_db)
        if not bool(silent.all()) and max_energy_db > -119.9999:
            first_active = int(np.argmin(silent))
            last_active = int(silent.size - 1 - np.argmin(silent[::-1]))
            start_sample = first_active * FRAME_HOP
            end_sample = (
                original_len
                if last_active == silent.size - 1
                else last_active * FRAME_HOP + FRAME_LEN
            )
            if end_sample - start_sample >= FRAME_LEN:
                current = current[start_sample:end_sample]
                trimmed_samples = original_len - int(current.numel())
                applied_trim = True

    applied_noise = False
    if u_noise < P_NOISE:
        energies_db = frame_energy_db(current)
        max_energy_db = float(np.max(energies_db))
        noise_power = 10.0 ** ((max_energy_db - noise_db) / 10.0)
        noise_std = math.sqrt(noise_power)
        noise = rng.normal(loc=0.0, scale=noise_std, size=int(current.numel()))
        current_np = current.detach().cpu().numpy().astype(np.float64) + noise
        current = torch.from_numpy(current_np.astype(np.float32))
        applied_noise = True

    meta: dict[str, Any] = {
        "applied_trim": applied_trim,
        "trimmed_samples": trimmed_samples,
        "trim_db": trim_db,
        "applied_noise": applied_noise,
        "noise_db": noise_db,
    }
    return current.contiguous(), meta


def x1a_identity() -> dict[str, Any]:
    """Trả đặc tả X1A dạng JSON-safe kèm SHA-256 của file augment_x1a.py."""
    file_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "p_trim": X1A_PARAMETERS["p_trim"],
        "p_noise": X1A_PARAMETERS["p_noise"],
        "frame": X1A_PARAMETERS["frame"],
        "hop": X1A_PARAMETERS["hop"],
        "trim_db_range": list(X1A_PARAMETERS["trim_db_range"]),
        "noise_level_db_range": list(X1A_PARAMETERS["noise_level_db_range"]),
        "noise": X1A_PARAMETERS["noise"],
        "stage": X1A_PARAMETERS["stage"],
        "decision": X1A_PARAMETERS["decision"],
        "implementation_sha256": file_sha,
    }
