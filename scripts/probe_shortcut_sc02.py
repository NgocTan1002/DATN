"""SC-02: kiểm mô hình B0 v2, X1 cuối và X1R có dựa vào khoảng lặng, nền nhiễu (và DC với B0) trên dev."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0")

import numpy as np
import torch

from scripts import audit_shortcut_features as sc01
from scripts import probe_shortcut_dev as shared
from scripts import probe_shortcut_x1_final_d034 as d034
from src.data.amplitude import apply_amplitude_policy
from src.data.packed import PackedManifestDataset
from src.data.segment import fixed_length_segment
from src.data.xlsr import apply_xlsr_waveform_normalization
from src.metrics.bootstrap import confusion_at_threshold, fast_eer
from src.models.lfcc_lcnn import build_lcnn_from_config, build_lfcc_transform, lfcc_features
from src.models.xlsr import XLSRBinaryClassifier, load_xlsr_backbone

CACHE_DIR = ROOT / ".cache/sc02"
CACHE_SCALE2_DIR = ROOT / ".cache/sc02_scale2"
CACHE_X1A_DIR = ROOT / ".cache/sc02_x1a"
REGISTRY_V1_PATH = ROOT / "reports/model_registry_v1_draft.json"
REGISTRY_V1_FROZEN_PATH = ROOT / "reports/model_registry_v1.json"
REGISTRY_X1R_PATH = ROOT / "reports/model_registry_x1r_draft.json"
REGISTRY_SCALE2_PATH = ROOT / "reports/model_registry_scale2.json"
PRIOR_T22_PATH = ROOT / "reports/shortcut_probe_dev_x1_final.json"
DEV_MANIFEST_PATH = ROOT / "data/manifests/closed_dev_full_v1.csv"
DEV_ARTIFACT_DIR = ROOT / "data/processed/packed/closed_dev_full_v1"
LFCC_CONFIG_PATH = ROOT / "configs/lfcc_lcnn.json"
AUDIO_CONFIG_PATH = ROOT / "configs/audio.json"
WEIGHTS_DIR = ROOT / "data/raw/xlsr/wav2vec2-xls-r-300m"
X1A_RUN_ROOT = ROOT / "kaggle_outputs/x1a-d038-s1"
X1A_LATEST_PATH = X1A_RUN_ROOT / "checkpoints/xlsr_X1-L8-lr3e-5-aug_seed2026/LATEST.json"
X1A_REPORT_PATH = X1A_RUN_ROOT / "reports/xlsr_X1-L8-lr3e-5-aug_seed2026.json"
REPORT_JSON = ROOT / "reports/shortcut_probe_sc02.json"
REPORT_MD = ROOT / "reports/shortcut_probe_sc02.md"
REPORT_SCALE2_JSON = ROOT / "reports/shortcut_probe_sc02_scale2.json"
REPORT_SCALE2_MD = ROOT / "reports/shortcut_probe_sc02_scale2.md"
REPORT_X1A_JSON = ROOT / "reports/shortcut_probe_sc02_x1a.json"
REPORT_X1A_MD = ROOT / "reports/shortcut_probe_sc02_x1a.md"

MANIFEST_SHA = shared.MANIFEST_SHA
SUBSET_SHA = shared.SUBSET_SHA
PRETRAINED_SHA = {
    "pytorch_model.bin": "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0",
    "config.json": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
    "preprocessor_config.json": "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335",
}

SAMPLE_RATE = 16_000
SEGMENT_SAMPLES = 64_000
FRAME_LEN = 400
FRAME_HOP = 160
SILENCE_OFFSET_DB = 40.0
NOISE_OFFSET_DB = 45.0
NOISE_OFFSETS_DB: dict[str, float] = {
    "noise_floor": NOISE_OFFSET_DB,
    "noise_floor_30": 30.0,
}
NOISE_SEED_BASE = 2026
BLOCK_SIZE = 200
B0_MAX_PROB_DIFF = 1e-4
D038_EER_THRESHOLD = 0.01116211

MODEL_SPECS = (
    {
        "model_id": "B0-v2-seed2026",
        "family": "B0-v2",
        "registry": "v1",
        "conditions": ("trim_edges", "noise_floor", "dc_remove"),
        "batch_size": 8,
    },
    {
        "model_id": "X1-L8-lr3e-5-seed2026",
        "family": "X1",
        "registry": "v1",
        "conditions": ("trim_edges", "noise_floor"),
        "batch_size": 2,
    },
    {
        "model_id": "X1-L8-lr3e-5-lp7k-seed2026",
        "family": "X1R",
        "registry": "x1r",
        "conditions": ("trim_edges", "noise_floor"),
        "batch_size": 2,
    },
)
SCALE2_MODEL_SPECS = (
    {
        "model_id": "scale2-X1-L8-lr3e-5-seed2026",
        "family": "X1",
        "registry": "scale2",
        "conditions": ("trim_edges", "noise_floor"),
        "batch_size": 2,
    },
)
X1A_MODEL_SPECS = (
    {
        "model_id": "X1-L8-lr3e-5-aug-seed2026",
        "family": "X1A",
        "registry": "x1a_output",
        "conditions": ("trim_edges", "noise_floor", "noise_floor_30"),
        "overall_conditions": ("trim_edges", "noise_floor"),
        "batch_size": 2,
    },
    {
        "model_id": "X1-L8-lr3e-5-seed2026",
        "family": "X1",
        "registry": "v1",
        "conditions": ("noise_floor_30",),
        "batch_size": 2,
    },
)
VARIANTS = ("v1", "scale2", "x1a")
ALL_CONDITIONS = ("original", "trim_edges", "noise_floor", "noise_floor_30", "dc_remove")
LEVEL_ORDER = {"yếu": 0, "trung bình": 1, "mạnh": 2}
require = shared.require


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_utf8_stdio() -> None:
    """Đảm bảo stdout/stderr dùng UTF-8 nếu stream hỗ trợ reconfigure."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        encoding = getattr(stream, "encoding", None) or ""
        if encoding.lower().replace("_", "-") != "utf-8":
            reconfigure(encoding="utf-8")


def variant_specs(variant: str) -> tuple[dict[str, Any], ...]:
    require(variant in VARIANTS, "Biến thể SC-02 không hợp lệ: " + str(variant))
    if variant == "scale2":
        return SCALE2_MODEL_SPECS
    if variant == "x1a":
        return X1A_MODEL_SPECS
    return MODEL_SPECS


def resolve_variant_config(
    variant: str,
    *,
    cache_dir: Path | None = None,
    report_json: Path | None = None,
    report_md: Path | None = None,
    x1a_latest_path: Path | None = None,
    x1a_report_path: Path | None = None,
    v1_frozen_registry_path: Path | None = None,
) -> dict[str, Any]:
    """Trả cấu hình mô hình, registry, cache và report theo biến thể v1/scale2/x1a."""
    specs = variant_specs(variant)
    if variant == "scale2":
        resolved: dict[str, Any] = {
            "variant": "scale2",
            "specs": specs,
            "registry_paths": (REGISTRY_SCALE2_PATH,),
            "cache_dir": CACHE_SCALE2_DIR if cache_dir is None else cache_dir,
            "report_json": REPORT_SCALE2_JSON if report_json is None else report_json,
            "report_md": REPORT_SCALE2_MD if report_md is None else report_md,
        }
    elif variant == "x1a":
        resolved = {
            "variant": "x1a",
            "specs": specs,
            "registry_paths": (REGISTRY_V1_PATH,),
            "v1_frozen_registry_path": REGISTRY_V1_FROZEN_PATH if v1_frozen_registry_path is None else v1_frozen_registry_path,
            "x1a_latest_path": X1A_LATEST_PATH if x1a_latest_path is None else x1a_latest_path,
            "x1a_report_path": X1A_REPORT_PATH if x1a_report_path is None else x1a_report_path,
            "cache_dir": CACHE_X1A_DIR if cache_dir is None else cache_dir,
            "report_json": REPORT_X1A_JSON if report_json is None else report_json,
            "report_md": REPORT_X1A_MD if report_md is None else report_md,
        }
    else:
        resolved = {
            "variant": "v1",
            "specs": specs,
            "registry_paths": (REGISTRY_V1_PATH, REGISTRY_X1R_PATH),
            "cache_dir": CACHE_DIR if cache_dir is None else cache_dir,
            "report_json": REPORT_JSON if report_json is None else report_json,
            "report_md": REPORT_MD if report_md is None else report_md,
        }
    paths_to_check: list[Path] = [
        *resolved["registry_paths"],
        resolved["cache_dir"],
        resolved["report_json"],
        resolved["report_md"],
    ]
    for extra_key in ("v1_frozen_registry_path", "x1a_latest_path", "x1a_report_path"):
        if extra_key in resolved:
            paths_to_check.append(resolved[extra_key])
    for path in paths_to_check:
        reject_test_path(path)
    return resolved


def reject_test_path(path: Path) -> None:
    require("closed_test" not in str(path).lower(), "SC-02 từ chối đọc đường dẫn dữ liệu test.")


def noise_seed_for_file(file_name: str) -> int:
    """Seed tất định theo file: 2026 + 32 bit đầu của SHA-256 tên file."""
    digest = hashlib.sha256(file_name.encode("utf-8")).digest()
    return NOISE_SEED_BASE + int.from_bytes(digest[:4], "big")


def apply_full_transform(
    raw_waveform: torch.Tensor | np.ndarray,
    condition: str,
    file_name: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Áp biến đổi SC-02 lên waveform gốc dài đầy đủ sau peak, trước khi tạo đoạn 4 giây."""
    require(condition in ALL_CONDITIONS, "Điều kiện SC-02 không hợp lệ: " + str(condition))
    raw_tensor = raw_waveform if isinstance(raw_waveform, torch.Tensor) else torch.from_numpy(np.array(raw_waveform, dtype=np.float32, copy=True))
    require(raw_tensor.ndim == 1 and raw_tensor.numel() > 0, "Waveform phải là 1D khác rỗng.")
    base_full = apply_amplitude_policy(raw_tensor, "peak").waveform
    original_len = int(base_full.numel())
    meta: dict[str, Any] = {"original_samples": original_len, "trimmed_samples": 0, "fallback_kept": False}

    if condition == "original":
        return base_full, meta

    if condition == "trim_edges":
        energies_db = sc01.compute_frame_energies_db(base_full.numpy())
        max_energy_db = float(np.max(energies_db))
        silent = energies_db < (max_energy_db - SILENCE_OFFSET_DB)
        if bool(silent.all()) or max_energy_db <= -119.9999:
            meta["fallback_kept"] = True
            return base_full, meta
        first_active = int(np.argmin(silent))
        last_active = int(silent.size - 1 - np.argmin(silent[::-1]))
        start_sample = first_active * FRAME_HOP
        end_sample = original_len if last_active == silent.size - 1 else last_active * FRAME_HOP + FRAME_LEN
        if end_sample - start_sample < FRAME_LEN:
            meta["fallback_kept"] = True
            return base_full, meta
        trimmed = base_full[start_sample:end_sample]
        meta["trimmed_samples"] = original_len - int(trimmed.numel())
        return apply_amplitude_policy(trimmed, "peak").waveform, meta

    if condition in NOISE_OFFSETS_DB:
        offset_db = NOISE_OFFSETS_DB[condition]
        energies_db = sc01.compute_frame_energies_db(base_full.numpy())
        max_energy_db = float(np.max(energies_db))
        noise_power = 10.0 ** ((max_energy_db - offset_db) / 10.0)
        noise_std = math.sqrt(noise_power)
        rng = np.random.default_rng(noise_seed_for_file(file_name))
        noise = rng.normal(loc=0.0, scale=noise_std, size=original_len)
        noisy = (base_full.numpy().astype(np.float64) + noise).astype(np.float32)
        meta["noise_std"] = float(noise_std)
        meta["noise_offset_db"] = float(offset_db)
        return apply_amplitude_policy(torch.from_numpy(noisy), "peak").waveform, meta

    # dc_remove
    x = base_full.to(torch.float64)
    centered = (x - x.mean()).to(torch.float32)
    return apply_amplitude_policy(centered, "peak").waveform, meta


def prepare_model_segment(full_after_transform: torch.Tensor, family: str) -> torch.Tensor:
    """Tạo đoạn 4 giây (center crop / repeat-then-trim) và áp lowpass_7k + peak nếu là X1R."""
    segment = fixed_length_segment(full_after_transform, SEGMENT_SAMPLES, training=False)
    if family == "X1R":
        return shared.apply_condition(segment, "lowpass_7k", "bonafide")
    return segment


def classify_indicator(
    *,
    eer_ratio: float | None,
    eer_diff_pp: float,
    miss_vc_diff_pp: float,
    fpr_bonafide_diff_pp: float,
) -> dict[str, Any]:
    """Phân loại mức chỉ báo SC-02 theo quy tắc đã khóa ở bước 8."""
    strong = bool(
        miss_vc_diff_pp >= 10.0
        or (eer_ratio is not None and eer_ratio >= 3.0 and eer_diff_pp >= 1.0)
    )
    medium = bool(
        not strong
        and (
            miss_vc_diff_pp >= 3.0
            or (eer_ratio is not None and eer_ratio >= 1.5 and eer_diff_pp >= 0.5)
        )
    )
    level = "mạnh" if strong else ("trung bình" if medium else "yếu")
    poor_robustness = bool(fpr_bonafide_diff_pp >= 3.0 and miss_vc_diff_pp < 3.0)
    return {
        "level": level,
        "poor_robustness": poor_robustness,
        "labels": [level, "độ bền kém"] if poor_robustness else [level],
    }


def summarize_condition(
    labels: Sequence[int],
    utt_types: Sequence[str],
    scores: Sequence[float],
    threshold: float,
    *,
    orig_summary: dict[str, Any] | None = None,
    orig_scores: Sequence[float] | None = None,
    trim_meta: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    eer_val, _ = fast_eer(labels, scores)
    conf = confusion_at_threshold(labels, scores, threshold=threshold)
    fpr = float(conf["fpr"])
    miss_vc = float(conf["fnr"])
    out: dict[str, Any] = {
        "samples": len(labels),
        "eer": float(eer_val),
        "decision_threshold": float(threshold),
        "fpr_bonafide": fpr,
        "miss_vc": miss_vc,
        "confusion": conf,
    }
    if orig_summary is not None and orig_scores is not None:
        orig_eer = float(orig_summary["eer"])
        orig_fpr = float(orig_summary["fpr_bonafide"])
        orig_miss = float(orig_summary["miss_vc"])
        eer_ratio = float(eer_val / orig_eer) if orig_eer > 0.0 else None
        eer_diff_pp = float(100.0 * (eer_val - orig_eer))
        miss_diff_pp = float(100.0 * (miss_vc - orig_miss))
        fpr_diff_pp = float(100.0 * (fpr - orig_fpr))

        orig_pred = np.asarray([float(s) >= threshold for s in orig_scores], dtype=bool)
        new_pred = np.asarray([float(s) >= threshold for s in scores], dtype=bool)
        is_bonafide = np.asarray([u == "bonafide" for u in utt_types], dtype=bool)
        is_vc = ~is_bonafide

        flips = {
            "total": int((orig_pred != new_pred).sum()),
            "bonafide_to_spoof": int((is_bonafide & (~orig_pred) & new_pred).sum()),
            "bonafide_spoof_to_bonafide": int((is_bonafide & orig_pred & (~new_pred)).sum()),
            "vc_to_bonafide_missed": int((is_vc & orig_pred & (~new_pred)).sum()),
            "vc_bonafide_to_spoof": int((is_vc & (~orig_pred) & new_pred).sum()),
        }
        out["comparison_vs_original"] = {
            "eer_ratio": eer_ratio,
            "eer_diff_pp": eer_diff_pp,
            "miss_vc_diff_pp": miss_diff_pp,
            "fpr_bonafide_diff_pp": fpr_diff_pp,
            "decision_flips": flips,
        }
        out["indicator"] = classify_indicator(
            eer_ratio=eer_ratio,
            eer_diff_pp=eer_diff_pp,
            miss_vc_diff_pp=miss_diff_pp,
            fpr_bonafide_diff_pp=fpr_diff_pp,
        )

    if trim_meta is not None:
        bf_trimmed = [m["trimmed_samples"] / SAMPLE_RATE for m, u in zip(trim_meta, utt_types, strict=True) if u == "bonafide"]
        vc_trimmed = [m["trimmed_samples"] / SAMPLE_RATE for m, u in zip(trim_meta, utt_types, strict=True) if u == "voice_conversion"]
        bf_nonzero = [v for v in bf_trimmed if v > 0]
        vc_nonzero = [v for v in vc_trimmed if v > 0]
        out["trim_details"] = {
            "bonafide_trimmed_count": len(bf_nonzero),
            "vc_trimmed_count": len(vc_nonzero),
            "total_trimmed_count": len(bf_nonzero) + len(vc_nonzero),
            "fallback_kept_count": sum(1 for m in trim_meta if m.get("fallback_kept")),
            "bonafide_trimmed_duration_s_median_all": float(np.median(bf_trimmed)),
            "vc_trimmed_duration_s_median_all": float(np.median(vc_trimmed)),
            "bonafide_trimmed_duration_s_median_trimmed_only": float(np.median(bf_nonzero)) if bf_nonzero else 0.0,
            "vc_trimmed_duration_s_median_trimmed_only": float(np.median(vc_nonzero)) if vc_nonzero else 0.0,
        }
    return out


class SC02BlockStore:
    def __init__(self, root: Path, identity_sha: str) -> None:
        self.root = root
        self.identity_sha = identity_sha

    def path(self, model_id: str, condition: str, start: int) -> Path:
        return self.root / model_id / condition / f"{start:06d}.json"

    def load(self, model_id: str, condition: str, start: int, files: Sequence[str], checkpoint_sha: str) -> dict[str, Any] | None:
        path = self.path(model_id, condition, start)
        if not path.is_file():
            return None
        value = shared.read_json(path)
        body = {k: v for k, v in value.items() if k != "body_sha256"}
        require(shared.digest(body) == value.get("body_sha256"), "Checksum khối SC-02 hỏng: " + str(path))
        require(value.get("identity_sha256") == self.identity_sha, "Identity khối SC-02 khác.")
        require(value.get("checkpoint_sha256") == checkpoint_sha, "Checkpoint SHA khối SC-02 lệch.")
        require(value.get("model_id") == model_id and value.get("condition") == condition and value.get("start") == start, "Vị trí khối sai.")
        require(value.get("files_sha256") == shared.file_list_sha(files), "Files SHA khối SC-02 lệch.")
        require([r["file"] for r in value["records"]] == list(files), "Thứ tự file trong khối SC-02 lệch.")
        return value

    def save(
        self,
        model_id: str,
        condition: str,
        start: int,
        files: Sequence[str],
        checkpoint_sha: str,
        records: list[dict[str, Any]],
        seconds: float,
    ) -> None:
        require([r["file"] for r in records] == list(files), "Danh sách file ghi khối SC-02 lệch.")
        body = {
            "version": 1,
            "model_id": model_id,
            "condition": condition,
            "start": start,
            "identity_sha256": self.identity_sha,
            "checkpoint_sha256": checkpoint_sha,
            "files_sha256": shared.file_list_sha(files),
            "records": records,
            "compute_seconds_allocated": float(seconds),
            "created_utc": utc(),
        }
        shared.atomic_json(self.path(model_id, condition, start), {**body, "body_sha256": shared.digest(body)}, replace=True)


def summarize_reference_saturation(
    reference_scores: Sequence[float],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Tóm tắt mức bão hòa float32 và độ phân giải logit của score tham chiếu."""
    values = np.asarray(reference_scores, dtype=np.float64)
    require(values.ndim == 1 and values.size > 0, "Thiếu score tham chiếu để thống kê bão hòa.")
    shared.stable_logit(values)
    probabilities = values.astype(np.float32)
    below = np.clip(np.nextafter(probabilities, np.float32(0), dtype=np.float32).astype(np.float64), 0.0, 1.0)
    above = np.clip(np.nextafter(probabilities, np.float32(1), dtype=np.float32).astype(np.float64), 0.0, 1.0)
    old = shared.stable_logit(probabilities.astype(np.float64))
    gaps = np.maximum(
        np.abs(shared.stable_logit(above) - old),
        np.abs(old - shared.stable_logit(below)),
    )
    summary: dict[str, Any] = {
        "samples": int(values.size),
        "saved_score_equal_one": int((probabilities == np.float32(1.0)).sum()),
        "saved_score_gap_over_0_05": int((gaps > 0.05).sum()),
    }
    if threshold is not None:
        summary["min_abs_distance_to_threshold"] = float(np.abs(values - float(threshold)).min())
    return summary


def check_b0_reproduction(observed_scores: Sequence[float], reference_scores: Sequence[float], threshold: float) -> dict[str, Any]:
    obs = np.asarray(observed_scores, dtype=np.float64)
    ref = np.asarray(reference_scores, dtype=np.float64)
    require(obs.shape == ref.shape and obs.size > 0, "Thiếu score khi kiểm tái tạo B0.")
    diff = np.abs(obs - ref)
    flips = (obs >= threshold) != (ref >= threshold)
    max_diff = float(diff.max())
    return {
        "criterion": "B0_abs_prob_diff_1e-4_and_0_flips",
        "passed": bool(max_diff <= B0_MAX_PROB_DIFF and int(flips.sum()) == 0),
        "samples": int(obs.size),
        "max_abs_probability_difference": max_diff,
        "median_abs_probability_difference": float(np.median(diff)),
        "decision_flips": int(flips.sum()),
    }


def load_model(spec: dict[str, Any], entry: dict[str, Any]) -> tuple[torch.nn.Module, torch.nn.Module | None]:
    checkpoint_path = ROOT / entry["checkpoint"]
    reject_test_path(checkpoint_path)
    require(checkpoint_path.is_file(), "Thiếu checkpoint: " + str(checkpoint_path))
    require(shared.sha256_file(checkpoint_path) == entry["checkpoint_sha256"], "SHA checkpoint lệch registry: " + spec["model_id"])

    if spec["family"] == "B0-v2":
        config = shared.read_json(LFCC_CONFIG_PATH)
        lfcc = build_lfcc_transform(config["lfcc"]).eval()
        model = build_lcnn_from_config(config)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(payload["model"], strict=True)
        model.eval().requires_grad_(False)
        del payload
        gc.collect()
        return model, lfcc

    torch.manual_seed(2026)
    model = XLSRBinaryClassifier(
        load_xlsr_backbone(WEIGHTS_DIR, local_files_only=True),
        num_unfrozen_layers=8,
        hidden_features=128,
        dropout=0.2,
    )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    saved = payload["model"]
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    require(set(saved) == expected and sum(p.numel() for p in saved.values()) == 101032193, "Tham số checkpoint XLS-R lệch.")
    missing, unexpected = model.load_state_dict(saved, strict=False)
    require(not unexpected and set(missing) == {n for n, p in model.named_parameters() if not p.requires_grad}, "Checkpoint XLS-R thiếu tham số.")
    model.eval().requires_grad_(False)
    del payload, saved
    gc.collect()
    return model, None


def predict_batch_list(
    model: torch.nn.Module,
    lfcc: torch.nn.Module | None,
    family: str,
    dataset: PackedManifestDataset,
    indices: Sequence[int],
    rows: Sequence[dict[str, Any]],
    condition: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            waveforms: list[torch.Tensor] = []
            metas: list[tuple[str, str, dict[str, Any]]] = []
            for idx in batch_indices:
                rec = dataset.records[idx]
                raw = np.asarray(dataset._waveforms[rec.offset_samples:rec.offset_samples + rec.num_samples], dtype="<f4")
                transformed, meta = apply_full_transform(raw, condition, rec.file)
                segment = prepare_model_segment(transformed, family)
                waveforms.append(segment)
                metas.append((rec.file, rec.utt_type, meta))
            batch = torch.stack(waveforms)
            if family == "B0-v2":
                assert lfcc is not None
                feats = lfcc_features(lfcc, batch).unsqueeze(1)
                logits = model(feats)
            else:
                batch = apply_xlsr_waveform_normalization(batch, "processor_zero_mean_unit_variance")
                logits = model(batch)
            require(bool(torch.isfinite(logits).all()), f"Logit không hữu hạn cho {family}/{condition}.")
            probs = torch.sigmoid(logits).tolist()
            for (file_name, utt_type, meta), prob, raw_logit in zip(metas, probs, logits.tolist(), strict=True):
                item: dict[str, Any] = {
                    "file": file_name,
                    "utt_type": utt_type,
                    "score": float(prob),
                    "raw_logit": float(raw_logit),
                }
                if condition == "trim_edges":
                    item["trimmed_samples"] = int(meta["trimmed_samples"])
                    item["fallback_kept"] = bool(meta["fallback_kept"])
                records.append(item)
    return records


def _repo_rel_or_abs(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_x1a_entry(latest_path: Path, report_path: Path) -> dict[str, Any]:
    """Dựng và kiểm toàn vẹn mục mô hình X1A trực tiếp từ output X1A-02 (không dùng registry)."""
    reject_test_path(latest_path)
    reject_test_path(report_path)
    require(latest_path.is_file(), "Thiếu LATEST.json của X1A: " + str(latest_path))
    require(report_path.is_file(), "Thiếu report nguồn của X1A: " + str(report_path))

    latest_data = shared.read_json(latest_path)
    report_data = shared.read_json(report_path)
    require(report_data.get("status") == "early_stopped", "Report X1A chưa đạt trạng thái early_stopped.")
    require(report_data.get("use_test") is False, "Report X1A có use_test khác False.")
    require(report_data.get("development_samples") == 38777, "development_samples của X1A phải là 38777.")

    identity = report_data.get("identity") or {}
    require(identity.get("run_id") == "X1-L8-lr3e-5-aug", "identity.run_id của X1A không khớp X1-L8-lr3e-5-aug.")
    aug_meta = identity.get("train_augmentation") or {}
    require(aug_meta.get("decision") == "D038", "identity.train_augmentation.decision của X1A không khớp D038.")

    best_latest = latest_data.get("best") or {}
    ctrl_best = (report_data.get("controller") or {}).get("best") or {}
    ckpt_best = (report_data.get("checkpoints") or {}).get("best") or {}
    best_gen = str(best_latest.get("generation") or "")
    require(bool(best_gen), "LATEST.json thiếu best.generation.")
    require(best_gen == str(ctrl_best.get("generation") or ""), "Generation best trong LATEST.json lệch controller.best.generation.")
    if "generation" in ckpt_best:
        require(best_gen == str(ckpt_best["generation"]), "Generation best trong LATEST.json lệch checkpoints.best.generation.")

    ckpt_path = latest_path.parent / best_gen / "checkpoint.pt"
    reject_test_path(ckpt_path)
    require(ckpt_path.is_file(), "Thiếu file checkpoint.pt best của X1A: " + str(ckpt_path))
    expected_ckpt_sha = str(best_latest.get("checkpoint_sha256") or "")
    require(bool(expected_ckpt_sha), "LATEST.json thiếu best.checkpoint_sha256.")
    actual_ckpt_sha = shared.sha256_file(ckpt_path)
    require(actual_ckpt_sha == expected_ckpt_sha, "SHA checkpoint.pt X1A lệch LATEST.json.")
    if "checkpoint_sha256" in ckpt_best:
        require(ckpt_best["checkpoint_sha256"] == expected_ckpt_sha, "SHA checkpoint.pt X1A lệch report.")

    dev = ctrl_best.get("development") or {}
    require(dev.get("threshold_source") == "development_eer", "threshold_source của X1A phải là development_eer.")
    decision_threshold = float(dev["decision_threshold"])
    dev_eer = float(dev["eer"])
    best_epoch = int(ctrl_best["epoch"])
    source_report_sha = shared.sha256_file(report_path)

    return {
        "model_id": "X1-L8-lr3e-5-aug-seed2026",
        "family": "X1A",
        "status": "present",
        "generation": best_gen,
        "best_epoch": best_epoch,
        "decision_threshold": decision_threshold,
        "dev_eer": dev_eer,
        "development_samples": int(report_data["development_samples"]),
        "checkpoint": _repo_rel_or_abs(ckpt_path),
        "checkpoint_sha256": expected_ckpt_sha,
        "source_report": _repo_rel_or_abs(report_path),
        "source_report_sha256": source_report_sha,
    }


def _verify_v1_x1_frozen_match(draft_entry: dict[str, Any], frozen_registry_path: Path) -> None:
    """Khẳng định decision_threshold và checkpoint_sha256 trong registry v1 draft khớp registry đóng băng."""
    reject_test_path(frozen_registry_path)
    require(frozen_registry_path.is_file(), "Thiếu registry v1 đóng băng: " + str(frozen_registry_path))
    frozen_payload = shared.read_json(frozen_registry_path)
    frozen_by_id = {e["model_id"]: e for e in frozen_payload.get("entries", [])}
    mid = draft_entry["model_id"]
    require(mid in frozen_by_id, "Thiếu mô hình trong registry v1 đóng băng: " + mid)
    frozen_entry = frozen_by_id[mid]
    require(
        draft_entry["decision_threshold"] == frozen_entry["decision_threshold"]
        and draft_entry["checkpoint_sha256"] == frozen_entry["checkpoint_sha256"],
        "Registry v1 draft lệch registry v1 đóng băng cho " + mid,
    )


def verify_and_prepare(
    variant: str = "v1",
    *,
    registry_paths: Sequence[Path] | None = None,
    x1a_latest_path: Path | None = None,
    x1a_report_path: Path | None = None,
    v1_frozen_registry_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[int], list[int], PackedManifestDataset, dict[str, Any], dict[str, Any]]:
    cfg = resolve_variant_config(
        variant,
        x1a_latest_path=x1a_latest_path,
        x1a_report_path=x1a_report_path,
        v1_frozen_registry_path=v1_frozen_registry_path,
    )
    specs = cfg["specs"]
    reg_paths = tuple(cfg["registry_paths"] if registry_paths is None else registry_paths)
    for p in (*reg_paths, PRIOR_T22_PATH, DEV_MANIFEST_PATH, DEV_ARTIFACT_DIR, LFCC_CONFIG_PATH, AUDIO_CONFIG_PATH, WEIGHTS_DIR):
        reject_test_path(p)
    entries: dict[str, dict[str, Any]] = {}
    for reg_path in reg_paths:
        reg_payload = shared.read_json(reg_path)
        for entry in reg_payload["entries"]:
            entries[entry["model_id"]] = entry
    if variant == "x1a":
        x1a_entry = build_x1a_entry(cfg["x1a_latest_path"], cfg["x1a_report_path"])
        entries[x1a_entry["model_id"]] = x1a_entry
        x1_id = "X1-L8-lr3e-5-seed2026"
        require(x1_id in entries, "Thiếu mô hình trong registry: " + x1_id)
        _verify_v1_x1_frozen_match(entries[x1_id], cfg["v1_frozen_registry_path"])

    prior = shared.read_json(PRIOR_T22_PATH)
    require(prior.get("subset_files_sha256") == SUBSET_SHA and shared.file_list_sha(prior["subset_files"]) == SUBSET_SHA, "SHA tập con T19b lệch.")

    rows = shared.read_dev_manifest(DEV_MANIFEST_PATH, MANIFEST_SHA)
    require(len(rows) == 38777, "Manifest dev-full phải có 38.777 mẫu.")
    selected = shared.subset_indices(rows)
    require([rows[i]["file"] for i in selected] == prior["subset_files"], "Thứ tự tập con khác T19b.")

    bonafide_indices = [i for i in selected if rows[i]["utt_type"] == "bonafide"]
    vc_indices = [i for i in selected if rows[i]["utt_type"] == "voice_conversion"]
    require(len(bonafide_indices) == 1000 and len(vc_indices) == 1000, "Tập con phải có đúng 1.000 bonafide và 1.000 VC.")
    sample_indices = bonafide_indices + vc_indices
    repro_indices = bonafide_indices[:100] + vc_indices[:100]
    sample_files = [rows[i]["file"] for i in sample_indices]
    sample_files_sha = shared.file_list_sha(sample_files)

    metadata = shared.read_json(DEV_ARTIFACT_DIR / "metadata.json")
    require(metadata.get("split") == "closed_dev" and metadata.get("target_sample_rate") == 16000, "Artifact phải là closed_dev 16 kHz.")
    inputs = {
        "manifest_sha256": MANIFEST_SHA,
        "subset_files_sha256": SUBSET_SHA,
        "sc02_2000_files_sha256": sample_files_sha,
        "audio_config_sha256": shared.sha256_file(AUDIO_CONFIG_PATH),
        "lfcc_config_sha256": shared.sha256_file(LFCC_CONFIG_PATH),
        "metadata_sha256": shared.sha256_file(DEV_ARTIFACT_DIR / "metadata.json"),
        "index_sha256": shared.sha256_file(DEV_ARTIFACT_DIR / "index.csv"),
        "waveforms_sha256": shared.sha256_file(DEV_ARTIFACT_DIR / "waveforms.f32"),
    }
    require(inputs["waveforms_sha256"] == metadata["waveforms_sha256"], "Checksum waveforms.f32 lệch metadata.")
    for k in ("audio_config_sha256", "metadata_sha256", "index_sha256", "waveforms_sha256", "manifest_sha256"):
        require(inputs[k] == prior["identity"]["inputs"][k], f"Checksum {k} lệch T19b/T22.")

    pretrained = {name: shared.sha256_file(WEIGHTS_DIR / name) for name in PRETRAINED_SHA}
    require(pretrained == PRETRAINED_SHA, "SHA pretrained XLS-R lệch D021.")

    models_info: dict[str, Any] = {}
    saved_scores: dict[str, list[float]] = {}
    for spec in specs:
        mid = spec["model_id"]
        require(mid in entries, "Thiếu mô hình trong registry: " + mid)
        entry = entries[mid]
        require(entry["status"] == "present", "Mục registry chưa present: " + mid)
        ckpt = ROOT / entry["checkpoint"]
        src_path = ROOT / entry["source_report"]
        reject_test_path(ckpt)
        reject_test_path(src_path)
        require(ckpt.is_file() and shared.sha256_file(ckpt) == entry["checkpoint_sha256"], "SHA checkpoint lệch registry: " + mid)
        src_sha = shared.sha256_file(src_path)
        if "source_report_sha256" in entry:
            require(src_sha == entry["source_report_sha256"], "SHA report nguồn lệch registry: " + mid)
        src_report = shared.read_json(src_path)
        best = src_report["controller"]["best"]
        dev = best["development"]
        require(best["generation"] == entry["generation"] and dev["decision_threshold"] == entry["decision_threshold"], "Report nguồn lệch registry: " + mid)
        recs = dev["records"]
        require(len(recs) == len(rows), "Report nguồn thiếu bản ghi dev-full: " + mid)
        for rec, row in zip(recs, rows, strict=True):
            require((rec["file"], rec["speaker_id"], rec["utt_type"], int(rec["label"])) == (row["file"], row["speaker_id"], row["utt_type"], int(row["binary_label"])), "Record report lệch manifest: " + mid)
        saved_scores[mid] = [float(recs[i]["score"]) for i in sample_indices]
        models_info[mid] = {
            "model_id": mid,
            "family": spec["family"],
            "generation": entry["generation"],
            "best_epoch": entry["best_epoch"],
            "decision_threshold": float(entry["decision_threshold"]),
            "checkpoint": entry["checkpoint"],
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "source_report": entry["source_report"],
            "source_report_sha256": src_sha,
        }

    dataset = shared.open_dev_artifact(DEV_ARTIFACT_DIR)
    try:
        require(len(dataset) == len(rows) and len({r.shard for r in dataset.records}) == 186, "Số mẫu/shard packed sai.")
        for packed, row in zip(dataset.records, rows, strict=True):
            require((packed.file, packed.speaker_id, packed.utt_type, packed.binary_label) == (row["file"], row["speaker_id"], row["utt_type"], int(row["binary_label"])), "Packed lệch manifest.")
    except Exception:
        dataset.close()
        raise

    identity = {
        "version": 1,
        "task": "SC-02",
        "use_test": False,
        "inputs": inputs,
        "pretrained": pretrained,
        "models": models_info,
        "lowpass_7k": shared.filter_parameters("lowpass_7k"),
        "sample_count": len(sample_indices),
        "repro_count": len(repro_indices),
        "sample_shards": len({rows[i]["shard"] for i in sample_indices}),
        "torch_version": str(torch.__version__),
    }
    if variant == "scale2":
        identity["variant"] = "scale2"
        identity["registry_scale2_sha256"] = shared.sha256_file(reg_paths[0])
    elif variant == "x1a":
        identity["variant"] = "x1a"
        identity["registry_v1_sha256"] = shared.sha256_file(reg_paths[0])
        identity["registry_v1_frozen_sha256"] = shared.sha256_file(cfg["v1_frozen_registry_path"])
    return identity, rows, sample_indices, repro_indices, dataset, entries, saved_scores


def compute_overall_indicator_level(spec: dict[str, Any], conditions_out: dict[str, Any]) -> str:
    """Tính mức chỉ báo tổng của mô hình theo danh sách điều kiện gộp (X1A bỏ qua noise_floor_30)."""
    overall_conditions = spec.get("overall_conditions", spec["conditions"])
    return max(
        (conditions_out[c]["indicator"]["level"] for c in overall_conditions),
        key=lambda lvl: LEVEL_ORDER[lvl],
    )


def compute_d038_criteria(
    *,
    x1a_dev_eer: float,
    x1a_overall_level: str,
    x1_v1_overall_level: str,
    x1a_nf30_level: str,
    x1_nf30_level: str,
    eer_threshold: float = D038_EER_THRESHOLD,
) -> dict[str, Any]:
    """Đánh giá 3 tiêu chí đăng ký trước của D038 mục 4."""
    for lvl in (x1a_overall_level, x1_v1_overall_level, x1a_nf30_level, x1_nf30_level):
        require(lvl in LEVEL_ORDER, "Mức chỉ báo không hợp lệ trong D038: " + str(lvl))
    require(math.isfinite(x1a_dev_eer) and 0.0 <= x1a_dev_eer <= 1.0, "EER dev của X1A không hợp lệ.")

    c1_passed = bool(x1a_dev_eer <= eer_threshold)
    c2_passed = bool(LEVEL_ORDER[x1a_overall_level] < LEVEL_ORDER[x1_v1_overall_level])
    c3_passed = bool(LEVEL_ORDER[x1a_nf30_level] <= LEVEL_ORDER[x1_nf30_level])
    return {
        "decision": "D038",
        "eer_dev_full": {
            "criterion": "EER dev-full <= 1,116211% (X1 ×1 seed 2026 + 0,30 điểm %)",
            "x1a_eer": float(x1a_dev_eer),
            "threshold_eer": float(eer_threshold),
            "passed": c1_passed,
        },
        "sc02_overall": {
            "criterion": "overall(X1A, trim_edges/noise_floor) < overall(X1 ×1 seed 2026)",
            "x1a_level": x1a_overall_level,
            "x1_v1_level": x1_v1_overall_level,
            "included_conditions": ["trim_edges", "noise_floor"],
            "passed": c2_passed,
        },
        "noise_floor_30": {
            "criterion": "level(X1A, noise_floor_30) <= level(X1 ×1 seed 2026, noise_floor_30)",
            "x1a_level": x1a_nf30_level,
            "x1_level": x1_nf30_level,
            "passed": c3_passed,
        },
        "all_passed": bool(c1_passed and c2_passed and c3_passed),
    }


def load_v1_x1_reference(path: Path = REPORT_JSON) -> dict[str, Any]:
    """Đọc kết quả SC-02 cũ của X1-L8-lr3e-5-seed2026 từ report v1 đã lưu (không chạy lại)."""
    reject_test_path(path)
    require(path.is_file(), "Thiếu report SC-02 v1 để đối chiếu: " + str(path))
    payload = shared.read_json(path)
    target_id = "X1-L8-lr3e-5-seed2026"
    results = payload.get("results", {})
    require(target_id in results, f"Thiếu kết quả {target_id} trong {path.name}.")
    return {
        "model_id": target_id,
        "source_report": str(path),
        "source_report_sha256": shared.sha256_file(path),
        "overall_indicator_level": results[target_id]["overall_indicator_level"],
        "conditions": results[target_id]["conditions"],
    }


def render_markdown(report: dict[str, Any], *, specs: Sequence[dict[str, Any]] | None = None) -> str:
    variant = report.get("variant", "v1")
    active_specs = variant_specs(variant) if specs is None else specs
    if variant == "scale2":
        title = "# SC-02 (scale2) — Kiểm X1 ×2 dựa vào khoảng lặng và nền nhiễu trên dev"
    elif variant == "x1a":
        title = "# SC-02 (X1A / D038) — Kiểm X1A và điều kiện giữ riêng noise_floor_30 trên dev"
    else:
        title = "# SC-02 — Kiểm mô hình dựa vào khoảng lặng, nền nhiễu (và DC với B0) trên dev"
    lines = [
        title,
        "",
        f"- **Trạng thái:** {report['status']}; cập nhật UTC: {report['created_utc']}",
        f"- **Dữ liệu:** {report['data']['samples']:,} mẫu ({report['data']['bonafide_samples']:,} bonafide + {report['data']['vc_samples']:,} VC) trên {report['data']['shards']} shard từ tập con T19b (`{report['inputs']['sc02_2000_files_sha256']}`)",
        "- **Nguyên tắc:** biến đổi trên waveform gốc đầy đủ sau peak, trước crop/pad 4 giây; không đọc test, không dùng làm tiêu chí chọn mô hình.",
        "",
        "## Kiểm tái tạo trên 200 mẫu đầu (100 bonafide + 100 VC)",
        "",
        "| Mô hình | Tiêu chí | Đạt | Chi tiết |",
        "|---|---|---|---|",
    ]
    has_saturated_ref = False
    for spec in active_specs:
        mid = spec["model_id"]
        rep = report["reproduction"][mid]
        if spec["family"] == "B0-v2":
            detail = f"max |Δp|={rep['max_abs_probability_difference']:.3e}, flips={rep['decision_flips']}"
        else:
            detail = f"max |Δlogit|={rep['max_abs_logit_difference']:.5f}, gap={rep['max_float32_gap_logit']:.5f}, flips_out={rep['flips_outside_0_05_margin']}"
            sat = rep.get("reference_saturation")
            if isinstance(sat, dict):
                detail += (
                    f", score lưu = 1.0: {sat['saved_score_equal_one']}/{sat['samples']}, "
                    f"gap > 0,05: {sat['saved_score_gap_over_0_05']}/{sat['samples']}"
                )
                if int(sat.get("saved_score_equal_one", 0)) > 0:
                    has_saturated_ref = True
        lines.append(f"| {mid} | {rep['criterion']} | {'đạt' if rep['passed'] else 'không đạt'} | {detail} |")
    if has_saturated_ref:
        lines.extend([
            "",
            "Ở mẫu có score lưu bão hòa (1.0 dạng float32), dung sai D034 = 0,05 + gap lớn nên phép tái tạo không kiểm chặt; kết luận đổi quyết định vẫn hợp lệ vì 0 mẫu đổi quyết định.",
        ])

    lines.extend([
        "",
        "## Kết quả theo mô hình × điều kiện",
        "",
        "| Mô hình | Điều kiện | EER % | Miss VC % | FPR % | Tỷ số EER | Δ EER (đ%) | Δ Miss VC (đ%) | Δ FPR (đ%) | Đổi QĐ | Chỉ báo | Thời gian (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for spec in active_specs:
        mid = spec["model_id"]
        if mid not in report["results"]:
            continue
        mres = report["results"][mid]
        orig = mres["conditions"]["original"]
        lines.append(
            f"| {mid} | original (lưu) | {100*orig['eer']:.4f} | {100*orig['miss_vc']:.4f} | {100*orig['fpr_bonafide']:.4f} | 1.000 | +0.0000 | +0.0000 | +0.0000 | 0 | — | 0.00 |"
        )
        for cond in spec["conditions"]:
            c = mres["conditions"][cond]
            cmp = c["comparison_vs_original"]
            ind = ", ".join(c["indicator"]["labels"])
            ratio_str = f"{cmp['eer_ratio']:.3f}" if cmp["eer_ratio"] is not None else "—"
            sec = mres["timing"][cond]
            lines.append(
                f"| {mid} | {cond} | {100*c['eer']:.4f} | {100*c['miss_vc']:.4f} | {100*c['fpr_bonafide']:.4f} | "
                f"{ratio_str} | {cmp['eer_diff_pp']:+.4f} | {cmp['miss_vc_diff_pp']:+.4f} | {cmp['fpr_bonafide_diff_pp']:+.4f} | "
                f"{cmp['decision_flips']['total']} | {ind} | {sec:.2f} |"
            )

    lines.extend([
        "",
        "## Mức tổng theo mô hình và chi tiết trim_edges",
        "",
        "| Mô hình | Mức tổng | Số mẫu bị cắt (BF / VC) | Giữ nguyên (fallback) | Trung vị bị cắt BF / VC (s, toàn lớp) |",
        "|---|---|---|---:|---|",
    ])
    for spec in active_specs:
        mid = spec["model_id"]
        if mid not in report["results"]:
            continue
        mres = report["results"][mid]
        if "trim_edges" not in mres["conditions"]:
            continue
        td = mres["conditions"]["trim_edges"]["trim_details"]
        lines.append(
            f"| {mid} | **{mres['overall_indicator_level']}** | "
            f"{td['bonafide_trimmed_count']} / {td['vc_trimmed_count']} | {td['fallback_kept_count']} | "
            f"{td['bonafide_trimmed_duration_s_median_all']:.3f} / {td['vc_trimmed_duration_s_median_all']:.3f} |"
        )

    d038 = report.get("d038_criteria")
    if variant == "x1a" and isinstance(d038, dict):
        c1 = d038["eer_dev_full"]
        c2 = d038["sc02_overall"]
        c3 = d038["noise_floor_30"]
        lines.extend([
            "",
            "## Tiêu chí đăng ký trước D038 (mục 4)",
            "",
            "| Tiêu chí | Giá trị X1A | Mốc đối chiếu | Kết quả |",
            "|---|---|---|---|",
            f"| (i) EER dev-full (38.777 mẫu) | {100.0 * c1['x1a_eer']:.6f}% | ≤ {100.0 * c1['threshold_eer']:.6f}% | {'đạt' if c1['passed'] else 'không đạt'} |",
            f"| (ii) Mức tổng SC-02 (`trim_edges`, `noise_floor`) | **{c2['x1a_level']}** | < **{c2['x1_v1_level']}** (X1 ×1, `shortcut_probe_sc02.json`) | {'đạt' if c2['passed'] else 'không đạt'} |",
            f"| (iii) Điều kiện giữ riêng `noise_floor_30` (−30 dB) | **{c3['x1a_level']}** | ≤ **{c3['x1_level']}** (X1 ×1 seed 2026) | {'đạt' if c3['passed'] else 'không đạt'} |",
            "",
            f"- **Tổng hợp cả ba tiêu chí (`all_passed`):** **{'đạt' if d038['all_passed'] else 'không đạt'}**.",
        ])

    v1_ref = report.get("v1_reference")
    if variant == "scale2" and isinstance(v1_ref, dict):
        lines.extend([
            "",
            "## Đối chiếu với X1 ×1 (seed 2026, reports/shortcut_probe_sc02.json)",
            "",
            "| Mô hình (quy mô) | Điều kiện | EER % | Miss VC % | FPR % | Tỷ số EER | Δ EER (đ%) | Δ Miss VC (đ%) | Δ FPR (đ%) | Chỉ báo | Mức tổng |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        ref_entries: list[tuple[str, dict[str, Any]]] = [(f"{v1_ref['model_id']} (×1)", v1_ref)]
        s2_id = active_specs[0]["model_id"]
        if s2_id in report["results"]:
            ref_entries.append((f"{s2_id} (×2)", report["results"][s2_id]))
        for label, mres in ref_entries:
            overall = mres["overall_indicator_level"]
            orig = mres["conditions"]["original"]
            lines.append(
                f"| {label} | original (lưu) | {100*orig['eer']:.4f} | {100*orig['miss_vc']:.4f} | {100*orig['fpr_bonafide']:.4f} | 1.000 | +0.0000 | +0.0000 | +0.0000 | — | **{overall}** |"
            )
            for cond in ("trim_edges", "noise_floor"):
                c = mres["conditions"][cond]
                cmp = c["comparison_vs_original"]
                ind = ", ".join(c["indicator"]["labels"])
                ratio_str = f"{cmp['eer_ratio']:.3f}" if cmp["eer_ratio"] is not None else "—"
                lines.append(
                    f"| {label} | {cond} | {100*c['eer']:.4f} | {100*c['miss_vc']:.4f} | {100*c['fpr_bonafide']:.4f} | "
                    f"{ratio_str} | {cmp['eer_diff_pp']:+.4f} | {cmp['miss_vc_diff_pp']:+.4f} | {cmp['fpr_bonafide_diff_pp']:+.4f} | "
                    f"{ind} | **{overall}** |"
                )

    lines.extend(["", "## Giới hạn", ""])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def run_probe(
    *,
    variant: str = "v1",
    cache_dir: Path | None = None,
    report_json: Path | None = None,
    report_md: Path | None = None,
    v1_reference_path: Path = REPORT_JSON,
    x1a_latest_path: Path | None = None,
    x1a_report_path: Path | None = None,
    v1_frozen_registry_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    started = time.perf_counter()
    cfg = resolve_variant_config(
        variant,
        cache_dir=cache_dir,
        report_json=report_json,
        report_md=report_md,
        x1a_latest_path=x1a_latest_path,
        x1a_report_path=x1a_report_path,
        v1_frozen_registry_path=v1_frozen_registry_path,
    )
    specs = cfg["specs"]
    cache_dir = cfg["cache_dir"]
    report_json = cfg["report_json"]
    report_md = cfg["report_md"]
    v1_reference = load_v1_x1_reference(v1_reference_path) if variant in ("scale2", "x1a") else None

    cache_dir.mkdir(parents=True, exist_ok=True)
    identity, rows, sample_indices, repro_indices, dataset, entries, saved_scores = verify_and_prepare(
        variant=variant,
        x1a_latest_path=x1a_latest_path,
        x1a_report_path=x1a_report_path,
        v1_frozen_registry_path=v1_frozen_registry_path,
    )
    try:
        shared.atomic_json(
            cache_dir / "sample_list.json",
            {
                "subset_files_sha256": SUBSET_SHA,
                "sc02_2000_files_sha256": identity["inputs"]["sc02_2000_files_sha256"],
                "files": [rows[i]["file"] for i in sample_indices],
                "repro_200_files": [rows[i]["file"] for i in repro_indices],
            },
        )
        identity_sha = shared.digest(identity)
        store = SC02BlockStore(cache_dir / "blocks", identity_sha)

        sample_labels = [0 if rows[i]["utt_type"] == "bonafide" else 1 for i in sample_indices]
        sample_types = [rows[i]["utt_type"] for i in sample_indices]
        repro_pos = list(range(100)) + list(range(1000, 1100))

        reproduction_results: dict[str, Any] = {}
        model_results: dict[str, Any] = {}
        repro_failed = False

        for spec in specs:
            mid = spec["model_id"]
            family = spec["family"]
            entry = entries[mid]
            threshold = float(entry["decision_threshold"])
            orig_sample_scores = saved_scores[mid]
            orig_summary = summarize_condition(sample_labels, sample_types, orig_sample_scores, threshold)

            repro_cache = cache_dir / f"repro_{mid}.json"
            cached_repro = shared.read_json(repro_cache) if repro_cache.is_file() else None
            ref_repro = [orig_sample_scores[p] for p in repro_pos]
            if cached_repro is not None and cached_repro.get("identity_sha256") == identity_sha and cached_repro.get("reproduction", {}).get("passed") is True:
                repro = dict(cached_repro["reproduction"])
                print(json.dumps({"event": "repro_reused", "model_id": mid, "passed": True}, ensure_ascii=False), flush=True)
                loaded_model = None
                loaded_lfcc = None
            else:
                print(json.dumps({"event": "model_started", "model_id": mid}, ensure_ascii=False), flush=True)
                loaded_model, loaded_lfcc = load_model(spec, entry)
                repro_records = predict_batch_list(
                    loaded_model,
                    loaded_lfcc,
                    family,
                    dataset,
                    repro_indices,
                    rows,
                    "original",
                    spec["batch_size"],
                )
                if family == "B0-v2":
                    repro = check_b0_reproduction([r["score"] for r in repro_records], ref_repro, threshold)
                else:
                    repro = d034.check_logit_reproduction_d034(
                        [r["raw_logit"] for r in repro_records],
                        ref_repro,
                        threshold=threshold,
                        observed_scores=[r["score"] for r in repro_records],
                    )
                shared.atomic_json(repro_cache, {"identity_sha256": identity_sha, "reproduction": repro})
                print(json.dumps({"event": "repro_checked", "model_id": mid, **repro}, ensure_ascii=False), flush=True)

            repro["reference_saturation"] = summarize_reference_saturation(ref_repro, threshold=threshold)
            reproduction_results[mid] = repro
            if not repro["passed"]:
                repro_failed = True
                if loaded_model is not None:
                    del loaded_model, loaded_lfcc
                    gc.collect()
                continue

            conditions_out: dict[str, Any] = {"original": orig_summary}
            timing_out: dict[str, float] = {}
            for cond in spec["conditions"]:
                cond_records: list[dict[str, Any]] = []
                cond_seconds = 0.0
                for start in range(0, len(sample_indices), BLOCK_SIZE):
                    block_indices = sample_indices[start:start + BLOCK_SIZE]
                    block_files = [rows[i]["file"] for i in block_indices]
                    loaded_block = store.load(mid, cond, start, block_files, entry["checkpoint_sha256"])
                    if loaded_block is not None:
                        cond_records.extend(loaded_block["records"])
                        cond_seconds += float(loaded_block["compute_seconds_allocated"])
                    else:
                        if loaded_model is None:
                            loaded_model, loaded_lfcc = load_model(spec, entry)
                        t0 = time.perf_counter()
                        recs = predict_batch_list(loaded_model, loaded_lfcc, family, dataset, block_indices, rows, cond, spec["batch_size"])
                        sec = time.perf_counter() - t0
                        store.save(mid, cond, start, block_files, entry["checkpoint_sha256"], recs, sec)
                        cond_records.extend(recs)
                        cond_seconds += sec
                        print(
                            json.dumps(
                                {"event": "block_saved", "model_id": mid, "condition": cond, "start": start, "samples": len(recs), "seconds": sec},
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )
                trim_meta = cond_records if cond == "trim_edges" else None
                conditions_out[cond] = summarize_condition(
                    sample_labels,
                    sample_types,
                    [r["score"] for r in cond_records],
                    threshold,
                    orig_summary=orig_summary,
                    orig_scores=orig_sample_scores,
                    trim_meta=trim_meta,
                )
                timing_out[cond] = float(cond_seconds)
                print(
                    json.dumps(
                        {
                            "event": "condition_done",
                            "model_id": mid,
                            "condition": cond,
                            "eer": conditions_out[cond]["eer"],
                            "indicator": conditions_out[cond]["indicator"],
                            "seconds": cond_seconds,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

            if loaded_model is not None:
                del loaded_model, loaded_lfcc
                gc.collect()

            overall_level = compute_overall_indicator_level(spec, conditions_out)
            model_results[mid] = {
                "overall_indicator_level": overall_level,
                "conditions": conditions_out,
                "timing": timing_out,
                "total_compute_seconds": float(sum(timing_out.values())),
            }
    finally:
        dataset.close()

    total_wall = time.perf_counter() - started
    status = "blocked_reproduction" if repro_failed else "complete"
    if variant == "scale2":
        limitations = [
            "Chỉ kiểm tra seed huấn luyện 2026 của mô hình X1 ×2 (scale2-X1-L8-lr3e-5-seed2026).",
            "Phép kiểm bổ sung thực hiện sau khi đã mở cổng test (01/12/2026), chỉ đánh giá 2.000 mẫu (1.000 bonafide + 1.000 VC) thuộc tập con T19b trên closed_dev; không đọc test.",
            "Cắt khoảng lặng (trim_edges) và cộng nhiễu (noise_floor) cũng làm thay đổi nội dung hợp lệ hoặc biên phân đoạn 4 giây, nên EER tăng không thuần túy do lối tắt.",
            "noise_floor đồng thời là phép thử độ bền trước nhiễu cộng.",
            "Kết quả chỉ áp dụng cho VSASV-HF-public-snapshot-v1 và tập huấn luyện ×2 gồm 31.770 mẫu closed_train.",
        ]
    elif variant == "x1a":
        limitations = [
            "Chỉ kiểm tra 1 seed huấn luyện (2026) của X1A (X1-L8-lr3e-5-aug), nên không ước lượng được dao động giữa các seed.",
            "Tăng cường khi train của X1A dùng cùng họ biến đổi với SC-02 (trim_edges và nhiễu trắng Gauss), nên trim_edges và noise_floor chủ yếu đo độ bất biến với chính các biến đổi đó, không phải phép thử độc lập.",
            "Điều kiện noise_floor_30 (−30 dB, mạnh hơn vùng train [40, 60] dB) chỉ giữ riêng một phần vì vẫn là nhiễu trắng.",
            "D038 là thí nghiệm khám phá hậu nghiệm sau khi đã mở cổng và xem kết quả test-full (01/12/2026); X1A không đăng ký registry và không chấm test.",
            "Chỉ đánh giá 2.000 mẫu (1.000 bonafide + 1.000 VC) thuộc tập con T19b trên closed_dev (riêng EER tiêu chí (i) lấy trên đủ 38.777 mẫu closed_dev_full_v1); kết quả chỉ áp dụng cho VSASV-HF-public-snapshot-v1.",
        ]
    else:
        limitations = [
            "Chỉ kiểm tra seed huấn luyện 2026 cho mỗi họ mô hình.",
            "Chỉ đánh giá 2.000 mẫu (1.000 bonafide + 1.000 VC) thuộc tập con T19b trên closed_dev; không đọc test.",
            "Cắt khoảng lặng (trim_edges) và cộng nhiễu (noise_floor) cũng làm thay đổi nội dung hợp lệ hoặc biên phân đoạn 4 giây, nên EER tăng không thuần túy do lối tắt.",
            "noise_floor đồng thời là phép thử độ bền trước nhiễu cộng.",
            "Kết quả chỉ áp dụng cho VSASV-HF-public-snapshot-v1 và tập 15.885 mẫu closed_train.",
        ]

    definitions: dict[str, Any] = {
        "transform_stage": "waveform gốc dài đầy đủ sau peak, trước fixed_length_segment(64000, training=False), rồi re-peak",
        "trim_edges": "khung 400 mẫu bước 160, dB=10*log10(mean(x^2)+1e-12), lặng < max-40 dB; cắt chuỗi lặng đầu/cuối; giữ nguyên nếu toàn lặng hoặc còn < 400 mẫu",
        "noise_floor": "cộng nhiễu trắng Gauss công suất = (max_frame_energy_db - 45 dB), default_rng(2026 + uint32_be(SHA256(file)[:4]))",
        "dc_remove": "trừ trung bình toàn waveform gốc rồi peak lại (chỉ cho B0 v2)",
        "indicator_rules": {
            "strong": "miss_vc_diff_pp >= 10 hoặc (eer_ratio >= 3 và eer_diff_pp >= 1)",
            "medium": "không mạnh và (miss_vc_diff_pp >= 3 hoặc (eer_ratio >= 1.5 và eer_diff_pp >= 0.5))",
            "weak": "còn lại",
            "poor_robustness": "fpr_bonafide_diff_pp >= 3 và miss_vc_diff_pp < 3",
        },
    }
    if variant == "x1a":
        definitions["noise_floor_30"] = "cộng nhiễu trắng Gauss công suất = (max_frame_energy_db - 30 dB), default_rng(2026 + uint32_be(SHA256(file)[:4]))"

    report: dict[str, Any] = {
        "task": "SC-02",
        "status": status,
        "created_utc": utc(),
        "use_test": False,
        "trained": False,
        "inputs": identity["inputs"],
        "pretrained": identity["pretrained"],
        "models": identity["models"],
        "data": {
            "dev_samples": 38777,
            "dev_shards": 186,
            "samples": len(sample_indices),
            "bonafide_samples": 1000,
            "vc_samples": 1000,
            "shards": identity["sample_shards"],
            "repro_samples": len(repro_indices),
        },
        "definitions": definitions,
        "reproduction": reproduction_results,
        "results": model_results,
        "limitations": limitations,
        "wall_seconds": float(total_wall),
    }
    if variant == "scale2":
        report["variant"] = "scale2"
        report["registry_scale2_sha256"] = identity["registry_scale2_sha256"]
        report["v1_reference"] = v1_reference
    elif variant == "x1a":
        report["variant"] = "x1a"
        report["registry_v1_sha256"] = identity["registry_v1_sha256"]
        report["registry_v1_frozen_sha256"] = identity["registry_v1_frozen_sha256"]
        report["v1_reference"] = v1_reference
        x1a_id = "X1-L8-lr3e-5-aug-seed2026"
        x1_id = "X1-L8-lr3e-5-seed2026"
        if not repro_failed and x1a_id in model_results and x1_id in model_results:
            assert v1_reference is not None
            report["d038_criteria"] = compute_d038_criteria(
                x1a_dev_eer=float(entries[x1a_id]["dev_eer"]),
                x1a_overall_level=model_results[x1a_id]["overall_indicator_level"],
                x1_v1_overall_level=v1_reference["overall_indicator_level"],
                x1a_nf30_level=model_results[x1a_id]["conditions"]["noise_floor_30"]["indicator"]["level"],
                x1_nf30_level=model_results[x1_id]["conditions"]["noise_floor_30"]["indicator"]["level"],
            )
    shared.atomic_json(report_json, report)
    report_md.write_text(render_markdown(report, specs=specs), encoding="utf-8", newline="\n")
    return (3 if repro_failed else 0), report


def verify_only_summary(
    *,
    variant: str = "v1",
    x1a_latest_path: Path | None = None,
    x1a_report_path: Path | None = None,
    v1_frozen_registry_path: Path | None = None,
    v1_reference_path: Path = REPORT_JSON,
) -> dict[str, Any]:
    """Chạy toàn bộ kiểm đầu vào của verify_and_prepare mà không nạp model hay ghi report."""
    cfg = resolve_variant_config(
        variant,
        x1a_latest_path=x1a_latest_path,
        x1a_report_path=x1a_report_path,
        v1_frozen_registry_path=v1_frozen_registry_path,
    )
    if variant in ("scale2", "x1a"):
        load_v1_x1_reference(v1_reference_path)
    identity, _, sample_indices, _, dataset, entries, _ = verify_and_prepare(
        variant=variant,
        x1a_latest_path=x1a_latest_path,
        x1a_report_path=x1a_report_path,
        v1_frozen_registry_path=v1_frozen_registry_path,
    )
    try:
        models_out: list[dict[str, Any]] = []
        for spec in cfg["specs"]:
            mid = spec["model_id"]
            entry = entries[mid]
            models_out.append(
                {
                    "model_id": mid,
                    "family": spec["family"],
                    "checkpoint_sha256": entry["checkpoint_sha256"],
                    "decision_threshold": float(entry["decision_threshold"]),
                    "conditions": list(spec["conditions"]),
                }
            )
        return {
            "status": "verify_only_ok",
            "variant": variant,
            "samples": len(sample_indices),
            "subset_files_sha256": identity["inputs"]["subset_files_sha256"],
            "sc02_2000_files_sha256": identity["inputs"]["sc02_2000_files_sha256"],
            "models": models_out,
        }
    finally:
        dataset.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="v1")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main() -> int:
    ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        cfg = resolve_variant_config(
            args.variant,
            cache_dir=args.cache_dir,
            report_json=args.report_json,
            report_md=args.report_md,
        )
        if args.verify_only:
            summary = verify_only_summary(variant=cfg["variant"])
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
            return 0
        torch.set_num_threads(8)
        torch.set_num_interop_threads(1)
        code, report = run_probe(
            variant=cfg["variant"],
            cache_dir=cfg["cache_dir"],
            report_json=cfg["report_json"],
            report_md=cfg["report_md"],
        )
        summary = {mid: res["overall_indicator_level"] for mid, res in report["results"].items()}
        print(json.dumps({"status": report["status"], "overall_levels": summary, "wall_seconds": report["wall_seconds"]}, ensure_ascii=False), flush=True)
        return code
    except Exception as exc:
        print("LỖI SC-02: " + str(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
