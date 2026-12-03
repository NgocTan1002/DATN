"""Lõi suy luận ngoại tuyến cho chương trình minh họa phát hiện tiếng nói giả mạo."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

# Khóa chế độ ngoại tuyến trước khi nạp transformers/huggingface_hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import soundfile as sf
import torch
from torch import nn
import torchaudio

from src.data.amplitude import apply_amplitude_policy
from src.data.segment import fixed_length_segment
from src.data.xlsr import apply_xlsr_waveform_normalization
from src.models.xlsr import XLSRBinaryClassifier, load_xlsr_backbone

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_CONFIG_PATH = ROOT / "configs/audio.json"
DEFAULT_REGISTRY_PATHS = (
    ROOT / "reports/model_registry_v1.json",
    ROOT / "reports/model_registry_scale2.json",
)
DEFAULT_WEIGHTS_DIR = ROOT / "data/raw/xlsr/wav2vec2-xls-r-300m"

SUPPORTED_EXTENSIONS = frozenset({".wav", ".flac", ".ogg", ".mp3"})
ELIGIBLE_X1_FAMILIES = frozenset({"X1", "X1-scale2"})
EXPECTED_XLSR_TRAINABLE_PARAMS = 101_032_193
MAX_DURATION_S = 120.0
XLSR_NUM_UNFROZEN_LAYERS = 8
XLSR_HIDDEN_FEATURES = 128
XLSR_DROPOUT = 0.2


@dataclass(frozen=True)
class DemoAudioConfig:
    """Tham số tiền xử lý và chia cửa sổ đọc từ configs/audio.json."""

    target_sample_rate: int
    amplitude_policy: str
    peak_target: float
    rms_target_dbfs: float
    minimum_input_rms_dbfs: float
    numeric_epsilon: float
    segment_samples: int
    window_seconds: float
    hop_seconds: float
    window_samples: int
    hop_samples: int
    include_final_window: bool
    file_score_aggregation: str
    report_max_window: bool
    threshold_source: str


@dataclass(frozen=True)
class DemoModelInfo:
    """Thông tin mô hình đã chọn từ registry chính thức."""

    model_id: str
    family: str
    dev_eer: float
    decision_threshold: float
    checkpoint_relpath: str
    checkpoint_path: Path
    checkpoint_sha256: str
    source_report: str
    registry_path: Path
    training_seed: int | None = None


def reject_closed_test_path(path: str | Path) -> None:
    """Từ chối mọi đường dẫn có chứa closed_test."""
    if "closed_test" in str(path).lower():
        raise ValueError(
            f"Từ chối truy cập đường dẫn chứa closed_test trong demo: {path}"
        )


def sha256_file(path: Path) -> str:
    """Tính SHA-256 của một tệp bằng hashlib."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_demo_audio_config(
    config_path: str | Path = DEFAULT_AUDIO_CONFIG_PATH,
) -> DemoAudioConfig:
    """Đọc tham số âm thanh và cửa sổ suy luận demo từ configs/audio.json."""
    path = Path(config_path)
    reject_closed_test_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình âm thanh: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    waveform = raw["waveform"]
    amp = waveform["amplitude_policy"]
    seg = raw["segmentation"]
    demo = raw["demo_inference"]

    target_sr = int(waveform["target_sample_rate_hz"])
    window_seconds = float(demo["window_seconds"])
    hop_seconds = float(demo["hop_seconds"])
    window_samples = int(round(window_seconds * target_sr))
    hop_samples = int(round(hop_seconds * target_sr))
    segment_samples = int(seg["samples"])

    if target_sr <= 0:
        raise ValueError("target_sample_rate_hz phải lớn hơn 0.")
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("Kích thước cửa sổ và bước nhảy phải lớn hơn 0.")
    if window_samples != segment_samples:
        raise ValueError(
            "window_samples từ demo_inference không khớp segmentation.samples."
        )
    if demo["file_score_aggregation"] != "mean_window_probability":
        raise ValueError(
            f"Phương pháp tổng hợp score không được hỗ trợ: {demo['file_score_aggregation']}"
        )

    return DemoAudioConfig(
        target_sample_rate=target_sr,
        amplitude_policy="peak",
        peak_target=float(amp["peak_target"]),
        rms_target_dbfs=float(amp["rms_target_dbfs"]),
        minimum_input_rms_dbfs=float(amp["minimum_input_rms_dbfs"]),
        numeric_epsilon=float(amp["numeric_epsilon"]),
        segment_samples=segment_samples,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        window_samples=window_samples,
        hop_samples=hop_samples,
        include_final_window=bool(demo["include_final_window"]),
        file_score_aggregation=str(demo["file_score_aggregation"]),
        report_max_window=bool(demo["report_max_window"]),
        threshold_source=str(demo["threshold_source"]),
    )


def _is_eligible_x1_entry(entry: dict[str, Any]) -> bool:
    family = str(entry.get("family", ""))
    model_id = str(entry.get("model_id", ""))
    if family not in ELIGIBLE_X1_FAMILIES:
        return False
    lowered = model_id.lower()
    if "lp7k" in lowered or "lowpass" in lowered or "x1r" in lowered:
        return False
    return entry.get("status") == "present"


def select_demo_model(
    registry_paths: Sequence[str | Path] = DEFAULT_REGISTRY_PATHS,
    *,
    model_id: str | None = None,
    root_dir: Path = ROOT,
) -> DemoModelInfo:
    """Chọn mô hình họ X1 (không lowpass) có dev_eer nhỏ nhất hoặc theo model_id."""
    if not registry_paths:
        raise ValueError("Danh sách registry không được rỗng.")

    candidates: list[DemoModelInfo] = []
    all_entries_by_id: dict[str, tuple[dict[str, Any], Path]] = {}

    for reg in registry_paths:
        reg_path = Path(reg)
        reject_closed_test_path(reg_path)
        if not reg_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy registry: {reg_path}")
        payload = json.loads(reg_path.read_text(encoding="utf-8"))
        for entry in payload.get("entries", []):
            eid = str(entry.get("model_id", ""))
            if eid:
                all_entries_by_id[eid] = (entry, reg_path)
            if not _is_eligible_x1_entry(entry):
                continue
            ckpt_rel = str(entry["checkpoint"])
            ckpt_path = (root_dir / ckpt_rel).resolve()
            reject_closed_test_path(ckpt_path)
            candidates.append(
                DemoModelInfo(
                    model_id=eid,
                    family=str(entry["family"]),
                    dev_eer=float(entry["dev_eer"]),
                    decision_threshold=float(entry["decision_threshold"]),
                    checkpoint_relpath=ckpt_rel,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=str(entry["checkpoint_sha256"]),
                    source_report=str(entry.get("source_report", "")),
                    registry_path=reg_path,
                    training_seed=(
                        int(entry["training_seed"])
                        if entry.get("training_seed") is not None
                        else None
                    ),
                )
            )

    if model_id is not None:
        if model_id not in all_entries_by_id:
            raise ValueError(f"Không tìm thấy model_id trong registry: {model_id}")
        raw_entry, raw_reg = all_entries_by_id[model_id]
        if not _is_eligible_x1_entry(raw_entry):
            raise ValueError(
                f"Mô hình {model_id} (family={raw_entry.get('family')}, "
                f"status={raw_entry.get('status')}) không thuộc họ X1 hợp lệ cho demo."
            )
        for cand in candidates:
            if cand.model_id == model_id:
                return cand
        raise ValueError(f"Không chọn được mô hình hợp lệ cho {model_id} từ {raw_reg}")

    if not candidates:
        raise ValueError(
            "Không tìm thấy mô hình họ X1 có status 'present' trong các registry."
        )

    return min(candidates, key=lambda item: (item.dev_eer, item.model_id))


def load_xlsr_from_info(
    info: DemoModelInfo,
    *,
    weights_dir: str | Path = DEFAULT_WEIGHTS_DIR,
    root_dir: Path = ROOT,
    backbone_loader: Callable[..., nn.Module] | None = None,
    expected_trainable_params: int = EXPECTED_XLSR_TRAINABLE_PARAMS,
    log_stream: Any = sys.stderr,
) -> XLSRBinaryClassifier:
    """Nạp mô hình XLS-R từ DemoModelInfo, kiểm tra SHA-256 checkpoint và số tham số trainable."""
    weights_path = Path(weights_dir)
    reject_closed_test_path(weights_path)
    reject_closed_test_path(info.checkpoint_path)

    if not info.checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp checkpoint cho {info.model_id}: {info.checkpoint_path}"
        )

    actual_sha = sha256_file(info.checkpoint_path)
    if actual_sha != info.checkpoint_sha256:
        raise ValueError(
            f"SHA-256 checkpoint của {info.model_id} không khớp registry: "
            f"thực tế={actual_sha}, registry={info.checkpoint_sha256}"
        )

    if not weights_path.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục trọng số XLS-R cục bộ: {weights_path}"
        )

    loader = load_xlsr_backbone if backbone_loader is None else backbone_loader
    torch.manual_seed(2026)
    backbone = loader(weights_path, local_files_only=True)
    model = XLSRBinaryClassifier(
        backbone,
        num_unfrozen_layers=XLSR_NUM_UNFROZEN_LAYERS,
        hidden_features=XLSR_HIDDEN_FEATURES,
        dropout=XLSR_DROPOUT,
    )

    payload = torch.load(
        info.checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"Định dạng checkpoint không hợp lệ: {info.checkpoint_path}")
    saved = payload["model"]
    expected_names = {n for n, p in model.named_parameters() if p.requires_grad}
    total_saved_params = sum(int(p.numel()) for p in saved.values())
    if set(saved.keys()) != expected_names or total_saved_params != expected_trainable_params:
        raise ValueError(
            f"Tham số trainable trong checkpoint {info.model_id} không khớp "
            f"(số tensor={len(saved)}/{len(expected_names)}, "
            f"tổng tham số={total_saved_params}/{expected_trainable_params})."
        )

    missing, unexpected = model.load_state_dict(saved, strict=False)
    frozen_names = {n for n, p in model.named_parameters() if not p.requires_grad}
    if unexpected or set(missing) != frozen_names:
        raise ValueError(
            f"Nạp state_dict cho {info.model_id} bị thiếu hoặc dư tham số."
        )

    model.eval().requires_grad_(False)
    del payload, saved
    gc.collect()

    if log_stream is not None:
        try:
            reg_display = info.registry_path.relative_to(root_dir).as_posix()
        except ValueError:
            reg_display = str(info.registry_path)
        print(
            f"[DEMO] model_id={info.model_id} | dev_eer={info.dev_eer:.6f} "
            f"({info.dev_eer * 100:.4f}%) | threshold={info.decision_threshold:.12g} "
            f"| registry={reg_display}",
            file=log_stream,
        )

    return model


def load_demo_model(
    *,
    model_id: str | None = None,
    registry_paths: Sequence[str | Path] = DEFAULT_REGISTRY_PATHS,
    weights_dir: str | Path = DEFAULT_WEIGHTS_DIR,
    root_dir: Path = ROOT,
    backbone_loader: Callable[..., nn.Module] | None = None,
    expected_trainable_params: int = EXPECTED_XLSR_TRAINABLE_PARAMS,
    log_stream: Any = sys.stderr,
) -> tuple[XLSRBinaryClassifier, DemoModelInfo]:
    """Nạp mô hình X1 đã chọn, kiểm tra SHA-256 checkpoint và số tham số trainable."""
    info = select_demo_model(registry_paths, model_id=model_id, root_dir=root_dir)
    model = load_xlsr_from_info(
        info,
        weights_dir=weights_dir,
        root_dir=root_dir,
        backbone_loader=backbone_loader,
        expected_trainable_params=expected_trainable_params,
        log_stream=log_stream,
    )
    return model, info


def decode_audio(
    path: str | Path,
    *,
    max_duration_s: float = MAX_DURATION_S,
) -> tuple[torch.Tensor, int]:
    """Giải mã tệp âm thanh (.wav/.flac/.ogg/.mp3) về float32 [-1, 1] và sample rate gốc."""
    audio_path = Path(path)
    reject_closed_test_path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp âm thanh: {audio_path}")

    suffix = audio_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Định dạng tệp '{suffix or '(không có đuôi)'}' không được hỗ trợ. "
            f"Chỉ hỗ trợ: {supported_list}."
        )

    try:
        data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError(f"Không giải mã được tệp âm thanh '{audio_path.name}': {exc}") from exc

    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"Tần số lấy mẫu không hợp lệ: {sample_rate}")

    array = np.asarray(data, dtype=np.float32)
    if array.size == 0 or array.shape[0] == 0:
        raise ValueError("Tệp âm thanh rỗng (0 mẫu).")
    if not np.isfinite(array).all():
        raise ValueError("Tệp âm thanh chứa giá trị NaN hoặc Inf.")

    duration_s = float(array.shape[0]) / float(sample_rate)
    if duration_s > max_duration_s:
        raise ValueError(
            f"Thời lượng âm thanh ({duration_s:.2f} giây) vượt quá giới hạn tối đa "
            f"{max_duration_s:.0f} giây."
        )

    tensor = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
    return tensor, int(sample_rate)


def to_mono(waveform: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Chuyển waveform 1 hoặc nhiều kênh (samples, channels) về mono float32."""
    tensor = (
        waveform.to(torch.float32)
        if isinstance(waveform, torch.Tensor)
        else torch.as_tensor(np.asarray(waveform, dtype=np.float32))
    )
    if tensor.ndim == 1:
        mono = tensor
    elif tensor.ndim == 2:
        if tensor.shape[1] == 0:
            raise ValueError("Waveform không có kênh âm thanh.")
        mono = (
            tensor[:, 0]
            if tensor.shape[1] == 1
            else tensor.mean(dim=1, dtype=torch.float32)
        )
    else:
        raise ValueError("Waveform phải có 1 hoặc 2 chiều.")

    if mono.numel() == 0:
        raise ValueError("Waveform rỗng sau khi chuyển mono.")
    if not torch.isfinite(mono).all():
        raise ValueError("Waveform chứa giá trị NaN hoặc Inf.")
    return mono.contiguous()


def resample_to_target(
    waveform: torch.Tensor,
    source_sample_rate: int,
    target_sample_rate: int = 16_000,
) -> torch.Tensor:
    """Resample waveform mono về target_sample_rate bằng torchaudio.functional.resample."""
    if source_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Tần số lấy mẫu phải lớn hơn 0.")
    if waveform.ndim != 1 or waveform.numel() == 0:
        raise ValueError("Waveform đưa vào resample phải là tensor mono khác rỗng.")
    if not torch.isfinite(waveform).all():
        raise ValueError("Waveform đưa vào resample chứa NaN hoặc Inf.")

    if source_sample_rate == target_sample_rate:
        return waveform.to(torch.float32).contiguous()

    resampled = torchaudio.functional.resample(
        waveform.to(torch.float32),
        source_sample_rate,
        target_sample_rate,
    )
    resampled = resampled.to(torch.float32).contiguous()
    if resampled.numel() == 0:
        raise ValueError("Waveform sau khi resample bị rỗng.")
    if not torch.isfinite(resampled).all():
        raise ValueError("Waveform sau khi resample chứa NaN hoặc Inf.")
    return resampled


def make_windows(
    n_samples: int,
    audio_config: DemoAudioConfig | None = None,
) -> list[tuple[int, int]]:
    """Tạo danh sách cửa sổ (start, end) theo đúng quy tắc configs/audio.json."""
    if n_samples <= 0:
        raise ValueError("Số mẫu của waveform phải lớn hơn 0.")

    cfg = load_demo_audio_config() if audio_config is None else audio_config
    window = cfg.window_samples
    hop = cfg.hop_samples

    if n_samples <= window:
        return [(0, n_samples)]

    windows: list[tuple[int, int]] = []
    start = 0
    while start + window <= n_samples:
        windows.append((start, start + window))
        start += hop

    if cfg.include_final_window and windows[-1][1] < n_samples:
        final_start = n_samples - window
        if final_start != windows[-1][0]:
            windows.append((final_start, n_samples))

    return windows


def preprocess_waveform_for_demo(
    waveform: torch.Tensor,
    native_sample_rate: int,
    audio_config: DemoAudioConfig,
) -> tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, bool, list[str]]:
    """Chạy tiền xử lý trùng pipeline huấn luyện/đánh giá trên một waveform đã giải mã."""
    mono = to_mono(waveform)
    resampled = resample_to_target(
        mono,
        native_sample_rate,
        audio_config.target_sample_rate,
    )
    amp_result = apply_amplitude_policy(
        resampled,
        "peak",
        peak_target=audio_config.peak_target,
        rms_target_dbfs=audio_config.rms_target_dbfs,
        minimum_input_rms_dbfs=audio_config.minimum_input_rms_dbfs,
        epsilon=audio_config.numeric_epsilon,
    )
    warnings: list[str] = []
    if amp_result.near_silence:
        warnings.append(
            "Cảnh báo: âm thanh gần như im lặng (RMS < "
            f"{audio_config.minimum_input_rms_dbfs:.0f} dBFS), "
            "giữ nguyên biên độ không khuếch đại theo chính sách peak."
        )

    full_peak = amp_result.waveform
    n_samples = int(full_peak.numel())
    windows = make_windows(n_samples, audio_config)

    if n_samples <= audio_config.window_samples:
        segments = [
            fixed_length_segment(
                full_peak,
                audio_config.segment_samples,
                training=False,
            )
        ]
    else:
        segments = [full_peak[start:end] for start, end in windows]

    batch = torch.stack(segments).to(torch.float32)
    normalized_batch = apply_xlsr_waveform_normalization(
        batch,
        "processor_zero_mean_unit_variance",
    )
    return full_peak, windows, normalized_batch, amp_result.near_silence, warnings


def predict_file(
    path: str | Path,
    model: nn.Module,
    model_info: DemoModelInfo,
    *,
    audio_config: DemoAudioConfig | None = None,
    max_duration_s: float = MAX_DURATION_S,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Suy luận một tệp âm thanh và trả về kết quả chi tiết kèm cửa sổ và timeline."""
    started = time.perf_counter()
    audio_path = Path(path)
    reject_closed_test_path(audio_path)

    cfg = load_demo_audio_config() if audio_config is None else audio_config
    if batch_size <= 0:
        raise ValueError("batch_size phải lớn hơn 0.")

    raw_waveform, native_sr = decode_audio(audio_path, max_duration_s=max_duration_s)
    duration_s = float(raw_waveform.shape[0]) / float(native_sr)

    _, windows, batch, near_silence, warnings = preprocess_waveform_for_demo(
        raw_waveform,
        native_sr,
        cfg,
    )

    logits_list: list[float] = []
    probs_list: list[float] = []
    with torch.inference_mode():
        for start in range(0, batch.shape[0], batch_size):
            chunk = batch[start : start + batch_size]
            logits = model(chunk)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            if not torch.isfinite(logits).all():
                raise ValueError("Mô hình trả về giá trị logit không hữu hạn.")
            probs = torch.sigmoid(logits)
            logits_list.extend(float(x) for x in logits.tolist())
            probs_list.extend(float(x) for x in probs.tolist())

    sr_target = float(cfg.target_sample_rate)
    window_scores = [
        {
            "start_s": float(start) / sr_target,
            "end_s": float(end) / sr_target,
            "p_spoof": float(prob),
        }
        for (start, end), prob in zip(windows, probs_list, strict=True)
    ]

    file_score = float(sum(probs_list) / len(probs_list))
    max_idx = max(range(len(window_scores)), key=lambda i: window_scores[i]["p_spoof"])
    max_win = dict(window_scores[max_idx])
    max_win["index"] = max_idx

    verdict = "Giả mạo" if file_score >= model_info.decision_threshold else "Thật"
    elapsed_s = float(time.perf_counter() - started)

    return {
        "file": audio_path.name,
        "model_id": model_info.model_id,
        "dev_eer": float(model_info.dev_eer),
        "threshold": float(model_info.decision_threshold),
        "sample_rate_goc": int(native_sr),
        "duration_s": float(duration_s),
        "n_windows": len(window_scores),
        "window_scores": window_scores,
        "window_logits": logits_list,
        "file_score": file_score,
        "max_window": max_win,
        "verdict": verdict,
        "near_silence": bool(near_silence),
        "warnings": warnings,
        "processing_time_s": elapsed_s,
    }
