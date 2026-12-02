"""ERR-01: Phân tích lỗi hậu nghiệm theo utt_type, người nói và đặc trưng audio."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Sequence
import uuid

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_shortcut_features as sc01
from src.data.amplitude import apply_amplitude_policy
from src.data.packed import PackedManifestDataset

DEFAULT_SCORING_ROOT = ROOT / "reports/test_scoring"
DEFAULT_REGISTRIES: tuple[Path, ...] = (
    ROOT / "reports/model_registry_v1.json",
    ROOT / "reports/model_registry_x1r.json",
    ROOT / "reports/model_registry_scale2.json",
)
DEFAULT_TEST_RESULTS = ROOT / "reports/test_results_v1.json"
DEFAULT_DEV_MANIFEST = ROOT / "data/manifests/closed_dev_full_v1.csv"
DEFAULT_DEV_ARTIFACT = ROOT / "data/processed/packed/closed_dev_full_v1"
DEFAULT_AUDIO_CONFIG = ROOT / "configs/audio.json"
DEFAULT_CACHE_DIR = ROOT / ".cache/err01"
DEFAULT_OUTPUT_JSON = ROOT / "reports/error_analysis_v1.json"
DEFAULT_OUTPUT_MD = ROOT / "reports/error_analysis_v1.md"

EXPECTED_TEST_SAMPLES = 30_698
EXPECTED_TEST_SHARDS = 162
EXPECTED_TEST_RUNS = 36
EXPECTED_DEV_SAMPLES = 38_777
EXPECTED_DEV_SHARDS = 186
DEV_MANIFEST_SHA256 = "a79f1bb2595bc46b08ce30b8652234b1858cc26e558e2ccd33632435df1a5360"

SAMPLE_RATE = 16_000
FRAME_LEN = 400
FRAME_HOP = 160
SILENCE_OFFSET_DB = 40.0
SILENCE_MAX_DB_FLOOR = -119.9999
FPR_FNR_TOL = 1e-12

UTT_TYPES: tuple[str, ...] = ("bonafide", "voice_conversion", "adversarial_attack", "replay")
SPOOF_UTT_TYPES: tuple[str, ...] = ("voice_conversion", "adversarial_attack", "replay")
MAIN_SYSTEMS: tuple[tuple[str, str], ...] = (
    ("B0-v2", "original"),
    ("X0", "original"),
    ("X1", "original"),
    ("X1R", "lowpass_7k"),
    ("B0-v2-scale2", "original"),
    ("X1-scale2", "original"),
)
SYSTEM_LABELS: dict[str, str] = {
    "B0-v2": "B0-v2",
    "X0": "X0",
    "X1": "X1",
    "X1R": "X1R (lp7k)",
    "B0-v2-scale2": "B0-v2 ×2",
    "X1-scale2": "X1 ×2",
}
BAND_LIMIT_FAMILIES: tuple[str, ...] = ("B0-v2", "X1")
BAND_LIMIT_CONDITIONS: tuple[str, ...] = ("roundtrip_40k", "lowpass_7k", "lowpass_4k")
D2_FAMILIES: tuple[str, ...] = ("B0-v2", "X1", "X1-scale2")
DEV_FEATURES: tuple[str, ...] = ("duration_s", "edge_silence_s", "noise_floor_db", "silence_ratio")
RAW_LOGIT_QUANTILES: tuple[int, ...] = (5, 25, 50, 75, 95)
HARD_SAMPLE_LIMIT = 30
FEATURE_CSV_COLUMNS: tuple[str, ...] = (
    "file",
    "speaker_id",
    "utt_type",
    "binary_label",
    "shard",
    "num_samples",
    *DEV_FEATURES,
)


def utc_now() -> str:
    """Trả về dấu thời gian UTC theo chuẩn ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def require(ok: bool, message: str) -> None:
    """Kiểm tra điều kiện bắt buộc và báo lỗi tiếng Việt khi sai."""
    if not ok:
        raise ValueError(message)


def reject_test_path(path: Path) -> None:
    """Từ chối mọi đường dẫn dữ liệu chứa 'closed_test' để không mở nhầm artifact/manifest test."""
    require("closed_test" not in str(path).lower(), f"ERR-01 từ chối đọc đường dẫn chứa 'closed_test': {path}")


def ensure_utf8_stdio() -> None:
    """Đảm bảo stdout/stderr xuất UTF-8 khi stream hỗ trợ reconfigure."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        encoding = getattr(stream, "encoding", None) or ""
        if encoding.lower().replace("_", "-") != "utf-8":
            reconfigure(encoding="utf-8")


def relpath(path: Path) -> str:
    """Chuyển đường dẫn sang dạng tương đối theo ROOT nếu có thể."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def sha256_file(path: Path) -> str:
    """Tính SHA-256 của một file trên đĩa."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_list_sha(files: Sequence[str]) -> str:
    """Tính SHA-256 tất định cho danh sách đường dẫn mẫu."""
    return hashlib.sha256(("\n".join(files) + "\n").encode("utf-8")).hexdigest()


def load_json(path: Path) -> Any:
    """Đọc JSON UTF-8 sau khi kiểm tra tồn tại."""
    require(path.is_file(), f"Không tìm thấy tệp JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    """Ghi JSON nguyên tử (UTF-8, thụt lề 2 dấu cách)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n"
        with tmp.open("wb") as handle:
            handle.write(data.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_text(path: Path, content: str) -> None:
    """Ghi tệp văn bản UTF-8 nguyên tử."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def mean_and_sd(values: Sequence[float]) -> tuple[float, float | None]:
    """Tính trung bình và độ lệch chuẩn mẫu (n >= 2)."""
    require(bool(values), "Cần ít nhất một giá trị để tính trung bình.")
    if len(values) == 1:
        return float(values[0]), None
    return float(statistics.mean(values)), float(statistics.stdev(values))


def load_registries(
    registry_paths: Sequence[Path],
    opened_paths: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Nạp các registry đã đóng băng và kiểm tra tính đầy đủ."""
    by_model_id: dict[str, dict[str, Any]] = {}
    meta: list[dict[str, Any]] = []
    for path in registry_paths:
        reject_test_path(path)
        payload = load_json(path)
        if opened_paths is not None:
            opened_paths.append(relpath(path))
        require(payload.get("complete") is True, f"Registry chưa hoàn tất (complete != true): {path.name}")
        entries = payload.get("entries")
        require(isinstance(entries, list) and bool(entries), f"Registry rỗng hoặc sai cấu trúc: {path.name}")
        for entry in entries:
            mid = str(entry["model_id"])
            require(mid not in by_model_id, f"Trùng model_id giữa các registry: {mid}")
            require(entry.get("status") == "present", f"Mô hình {mid} trong {path.name} chưa ở trạng thái present.")
            by_model_id[mid] = entry
        meta.append(
            {
                "path": relpath(path),
                "sha256": sha256_file(path),
                "decision": payload.get("decision"),
                "entry_count": len(entries),
            }
        )
    return by_model_id, meta


def load_and_validate_test_scores(
    scoring_root: Path,
    registry_by_id: dict[str, dict[str, Any]],
    *,
    expected_samples: int = EXPECTED_TEST_SAMPLES,
    expected_runs: int | None = EXPECTED_TEST_RUNS,
    opened_paths: list[str] | None = None,
) -> tuple[dict[tuple[str, int, str], dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Bước 1: Nạp và kiểm hợp lệ toàn bộ 36 file score test-full."""
    reject_test_path(scoring_root)
    require(scoring_root.is_dir(), f"Không tìm thấy thư mục score test: {scoring_root}")
    score_files = sorted(scoring_root.glob("**/test__*.json"))
    require(bool(score_files), f"Không tìm thấy file test__*.json nào trong {scoring_root}")
    if expected_runs is not None:
        require(
            len(score_files) == expected_runs,
            f"Tổng số file score test phải là {expected_runs}, tìm thấy {len(score_files)}.",
        )

    runs_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    inputs_meta: list[dict[str, Any]] = []
    ref_files: list[str] | None = None
    ref_labels: list[int] | None = None
    ref_speakers: list[str] | None = None
    ref_utt_types: list[str] | None = None

    for json_path in score_files:
        reject_test_path(json_path)
        payload = load_json(json_path)
        if opened_paths is not None:
            opened_paths.append(relpath(json_path))

        require(payload.get("complete") is True, f"File score chưa hoàn tất (complete != true): {json_path.name}")
        require(payload.get("split") == "test", f"File score không thuộc split='test': {json_path.name}")
        records = payload.get("records")
        require(
            payload.get("samples") == expected_samples
            and isinstance(records, list)
            and len(records) == expected_samples,
            f"Số mẫu trong {json_path.name} không khớp {expected_samples} (samples={payload.get('samples')}, len={len(records) if isinstance(records, list) else 'N/A'}).",
        )

        mid = str(payload.get("model_id", ""))
        condition = str(payload.get("condition", ""))
        require(mid in registry_by_id, f"model_id '{mid}' trong {json_path.name} không có trong registry.")
        reg_entry = registry_by_id[mid]
        require(
            payload.get("checkpoint_sha256") == reg_entry["checkpoint_sha256"],
            f"checkpoint_sha256 trong {json_path.name} không khớp registry cho {mid}.",
        )

        files: list[str] = []
        labels: list[int] = []
        speakers: list[str] = []
        utt_types: list[str] = []
        scores: list[float] = []
        raw_logits: list[float] = []
        for idx, rec in enumerate(records):
            f_name = str(rec["file"])
            lbl = int(rec["label"])
            spk = str(rec["speaker_id"])
            utt = str(rec["utt_type"])
            sc = float(rec["score"])
            lg = float(rec["raw_logit"])
            require(utt in UTT_TYPES, f"utt_type không hợp lệ tại {json_path.name}[{idx}]: {utt}")
            require((utt == "bonafide") == (lbl == 0), f"Nhãn và utt_type lệch nhau tại {json_path.name}[{idx}].")
            require(math.isfinite(sc) and math.isfinite(lg), f"Score hoặc raw_logit không hữu hạn tại {json_path.name}[{idx}].")
            files.append(f_name)
            labels.append(lbl)
            speakers.append(spk)
            utt_types.append(utt)
            scores.append(sc)
            raw_logits.append(lg)

        require(len(set(files)) == len(files), f"Danh sách file trong {json_path.name} có phần tử trùng.")
        if ref_files is None:
            ref_files = files
            ref_labels = labels
            ref_speakers = speakers
            ref_utt_types = utt_types
        else:
            require(
                files == ref_files and labels == ref_labels and speakers == ref_speakers and utt_types == ref_utt_types,
                f"Danh sách/thứ tự file hoặc siêu dữ liệu mẫu trong {json_path.name} lệch với lượt tham chiếu.",
            )

        family = str(reg_entry["family"])
        seed = int(reg_entry["training_seed"])
        key = (family, seed, condition)
        require(key not in runs_by_key, f"Trùng cặp (family, seed, condition): {key}")

        metrics = payload.get("metrics")
        if isinstance(metrics, dict) and "decision_threshold" in metrics:
            require(
                abs(float(metrics["decision_threshold"]) - float(reg_entry["decision_threshold"])) <= 1e-12,
                f"decision_threshold trong metrics lệch registry cho {mid}.",
            )

        file_sha = sha256_file(json_path)
        runs_by_key[key] = {
            "model_id": mid,
            "family": family,
            "training_seed": seed,
            "condition": condition,
            "decision_threshold": float(reg_entry["decision_threshold"]),
            "checkpoint_sha256": str(reg_entry["checkpoint_sha256"]),
            "input_path": relpath(json_path),
            "input_sha256": file_sha,
            "scores": np.asarray(scores, dtype=np.float64),
            "raw_logits": np.asarray(raw_logits, dtype=np.float64),
        }
        inputs_meta.append(
            {
                "model_id": mid,
                "family": family,
                "training_seed": seed,
                "condition": condition,
                "path": relpath(json_path),
                "sha256": file_sha,
                "checkpoint_sha256": str(reg_entry["checkpoint_sha256"]),
            }
        )

    require(
        ref_files is not None and ref_labels is not None and ref_speakers is not None and ref_utt_types is not None,
        "Không nạp được bản ghi nào từ thư mục score test.",
    )
    sample_meta = {
        "files": ref_files,
        "labels": np.asarray(ref_labels, dtype=np.int64),
        "speakers": ref_speakers,
        "utt_types": ref_utt_types,
        "files_sha256": file_list_sha(ref_files),
    }
    return runs_by_key, sample_meta, inputs_meta


def compute_error_mask(labels: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Tính mặt nạ lỗi nhị phân tại threshold (`score >= threshold` là spoof)."""
    require(math.isfinite(threshold), f"Threshold phải là số hữu hạn, nhận được: {threshold}")
    require(labels.shape == scores.shape and labels.ndim == 1, "labels và scores phải là mảng 1D cùng kích thước.")
    pred = (scores >= float(threshold)).astype(np.int64)
    return pred != labels


def compute_utt_type_error_rates(
    labels: np.ndarray,
    utt_types: Sequence[str],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Tính FPR bonafide và tỷ lệ bỏ sót theo từng utt_type tại threshold."""
    errors = compute_error_mask(labels, scores, threshold)
    utt_arr = np.asarray(utt_types, dtype=object)

    by_utt: dict[str, Any] = {}
    for utt in UTT_TYPES:
        mask = utt_arr == utt
        total = int(mask.sum())
        err_cnt = int(errors[mask].sum())
        rate = (err_cnt / total) if total > 0 else None
        entry: dict[str, Any] = {
            "count": total,
            "errors": err_cnt,
            "error_rate": float(rate) if rate is not None else None,
            "metric_name": "fpr" if utt == "bonafide" else "miss_rate",
        }
        if utt == "replay":
            entry["descriptive_only"] = True
        by_utt[utt] = entry

    bf_mask = labels == 0
    sp_mask = labels == 1
    fpr = float(errors[bf_mask].sum() / bf_mask.sum())
    fnr = float(errors[sp_mask].sum() / sp_mask.sum())
    return {
        "threshold": float(threshold),
        "overall_fpr": fpr,
        "overall_fnr": fnr,
        "by_utt_type": by_utt,
    }


def verify_against_test_results(
    runs_by_key: dict[tuple[str, int, str], dict[str, Any]],
    test_results_path: Path,
    labels: np.ndarray,
    utt_types: Sequence[str],
    *,
    tol: float = FPR_FNR_TOL,
    opened_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Đối chiếu FPR/FNR tính lại với reports/test_results_v1.json (sai lệch <= 1e-12)."""
    reject_test_path(test_results_path)
    payload = load_json(test_results_path)
    if opened_paths is not None:
        opened_paths.append(relpath(test_results_path))

    reported_runs = payload.get("runs")
    require(isinstance(reported_runs, list) and bool(reported_runs), "test_results_v1.json thiếu danh sách runs.")
    reported_by_pair = {(str(r["model_id"]), str(r["condition"])): r for r in reported_runs}

    max_fpr_diff = 0.0
    max_fnr_diff = 0.0
    checked_all = 0
    checked_main = 0
    main_set = set(MAIN_SYSTEMS)

    for (family, _, condition), run in sorted(runs_by_key.items()):
        pair = (run["model_id"], condition)
        require(pair in reported_by_pair, f"Thiếu lượt {pair} trong {test_results_path.name}.")
        rep = reported_by_pair[pair]
        recomputed = compute_utt_type_error_rates(labels, utt_types, run["scores"], run["decision_threshold"])
        fpr_diff = abs(recomputed["overall_fpr"] - float(rep["fpr"]))
        fnr_diff = abs(recomputed["overall_fnr"] - float(rep["fnr"]))
        require(
            fpr_diff <= tol and fnr_diff <= tol,
            f"FPR/FNR tính lại lệch {test_results_path.name} cho {pair}: ΔFPR={fpr_diff:.3e}, ΔFNR={fnr_diff:.3e}",
        )
        max_fpr_diff = max(max_fpr_diff, fpr_diff)
        max_fnr_diff = max(max_fnr_diff, fnr_diff)
        checked_all += 1
        if (family, condition) in main_set:
            checked_main += 1

    return {
        "reference_report": relpath(test_results_path),
        "reference_report_sha256": sha256_file(test_results_path),
        "tolerance": tol,
        "checked_total_runs": checked_all,
        "checked_main_runs": checked_main,
        "max_abs_fpr_diff": max_fpr_diff,
        "max_abs_fnr_diff": max_fnr_diff,
        "passed": True,
    }


def compute_speaker_error_stats(
    speakers: Sequence[str],
    utt_types: Sequence[str],
    errors: np.ndarray,
) -> dict[str, Any]:
    """Thống kê lỗi theo người nói, tỷ trọng top 10% và 10 người nói lỗi nhiều nhất."""
    require(
        len(speakers) == len(utt_types) == int(errors.size),
        "Độ dài speakers, utt_types và errors phải bằng nhau.",
    )
    by_spk: dict[str, dict[str, Any]] = {}
    for spk, utt, err in zip(speakers, utt_types, errors.tolist(), strict=True):
        entry = by_spk.get(spk)
        if entry is None:
            entry = {
                "speaker_id": spk,
                "samples": 0,
                "errors": 0,
                "by_utt_type": {},
            }
            by_spk[spk] = entry
        entry["samples"] += 1
        err_int = int(bool(err))
        entry["errors"] += err_int
        utt_slot = entry["by_utt_type"].setdefault(utt, {"samples": 0, "errors": 0})
        utt_slot["samples"] += 1
        utt_slot["errors"] += err_int

    per_speaker: list[dict[str, Any]] = []
    for spk in sorted(by_spk):
        item = by_spk[spk]
        item["error_rate"] = float(item["errors"] / item["samples"])
        per_speaker.append(item)

    total_speakers = len(per_speaker)
    require(total_speakers > 0, "Danh sách người nói không được rỗng.")
    total_errors = sum(s["errors"] for s in per_speaker)
    speakers_with_errors = sum(1 for s in per_speaker if s["errors"] > 0)

    sorted_by_err = sorted(per_speaker, key=lambda s: (-s["errors"], -s["error_rate"], s["speaker_id"]))
    top_k = max(1, math.ceil(0.10 * total_speakers))
    top_k_errors = sum(s["errors"] for s in sorted_by_err[:top_k])
    top_10pct_share = (top_k_errors / total_errors) if total_errors > 0 else 0.0

    rates = np.asarray([s["error_rate"] for s in per_speaker], dtype=np.float64)
    rate_quantiles = {
        "min": float(np.min(rates)),
        "p25": float(np.percentile(rates, 25)),
        "median": float(np.percentile(rates, 50)),
        "p75": float(np.percentile(rates, 75)),
        "p90": float(np.percentile(rates, 90)),
        "max": float(np.max(rates)),
    }

    return {
        "total_speakers": total_speakers,
        "total_errors": int(total_errors),
        "speakers_with_errors": int(speakers_with_errors),
        "top_10pct_rule": "top_k = max(1, ceil(0.10 * total_speakers)), xếp theo (-errors, -error_rate, speaker_id)",
        "top_10pct_speaker_count": int(top_k),
        "top_10pct_errors": int(top_k_errors),
        "top_10pct_error_share": float(top_10pct_share),
        "speaker_error_rate_quantiles": rate_quantiles,
        "top_10_speakers": sorted_by_err[:10],
        "per_speaker": sorted_by_err,
    }


def compute_seed_stability(
    utt_types: Sequence[str],
    error_masks_by_seed: dict[int, np.ndarray],
) -> tuple[dict[str, Any], set[int]]:
    """Đếm số mẫu sai ở 0/3, 1/3, 2/3, 3/3 seed của một hệ thống."""
    seeds = sorted(error_masks_by_seed)
    require(len(seeds) == 3, f"Cần đúng 3 seed để tính độ ổn định, nhận được: {seeds}")
    counts = np.zeros_like(error_masks_by_seed[seeds[0]], dtype=np.int64)
    for seed in seeds:
        counts += error_masks_by_seed[seed].astype(np.int64)

    utt_arr = np.asarray(utt_types, dtype=object)
    by_utt: dict[str, Any] = {}
    for utt in UTT_TYPES:
        mask = utt_arr == utt
        sub = counts[mask]
        by_utt[utt] = {
            "total": int(mask.sum()),
            "0_of_3": int((sub == 0).sum()),
            "1_of_3": int((sub == 1).sum()),
            "2_of_3": int((sub == 2).sum()),
            "3_of_3": int((sub == 3).sum()),
            "at_least_1_of_3": int((sub >= 1).sum()),
        }

    all_three_indices = set(np.flatnonzero(counts == 3).tolist())
    summary = {
        "seeds": seeds,
        "total_samples": int(counts.size),
        "0_of_3": int((counts == 0).sum()),
        "1_of_3": int((counts == 1).sum()),
        "2_of_3": int((counts == 2).sum()),
        "3_of_3": int((counts == 3).sum()),
        "at_least_1_of_3": int((counts >= 1).sum()),
        "by_utt_type": by_utt,
    }
    return summary, all_three_indices


def compute_system_overlap(error_sets: dict[str, set[int]]) -> dict[str, Any]:
    """Tính giao, Jaccard và tỷ lệ chồng lấn giữa các tập mẫu sai ở cả 3/3 seed."""
    names = list(error_sets)
    sizes = {name: len(error_sets[name]) for name in names}
    pairwise: dict[str, dict[str, Any]] = {}
    for a in names:
        pairwise[a] = {}
        set_a = error_sets[a]
        for b in names:
            set_b = error_sets[b]
            inter = len(set_a & set_b)
            union = len(set_a | set_b)
            jaccard = (inter / union) if union > 0 else 0.0
            frac_a_in_b = (inter / len(set_a)) if set_a else None
            pairwise[a][b] = {
                "intersection": int(inter),
                "union": int(union),
                "jaccard": float(jaccard),
                "fraction_of_row_in_col": float(frac_a_in_b) if frac_a_in_b is not None else None,
            }

    highlights: dict[str, Any] = {}
    if "X1" in error_sets and "B0-v2" in error_sets:
        inter = len(error_sets["X1"] & error_sets["B0-v2"])
        x1_n = len(error_sets["X1"])
        highlights["x1_in_b0_v2"] = {
            "intersection": int(inter),
            "x1_3of3_errors": int(x1_n),
            "b0_v2_3of3_errors": int(len(error_sets["B0-v2"])),
            "fraction_x1_in_b0": float(inter / x1_n) if x1_n > 0 else None,
            "jaccard": float(pairwise["X1"]["B0-v2"]["jaccard"]),
        }
    if "X1-scale2" in error_sets and "B0-v2-scale2" in error_sets:
        inter = len(error_sets["X1-scale2"] & error_sets["B0-v2-scale2"])
        x1s_n = len(error_sets["X1-scale2"])
        highlights["x1_scale2_in_b0_v2_scale2"] = {
            "intersection": int(inter),
            "x1_scale2_3of3_errors": int(x1s_n),
            "b0_v2_scale2_3of3_errors": int(len(error_sets["B0-v2-scale2"])),
            "fraction_x1_scale2_in_b0_scale2": float(inter / x1s_n) if x1s_n > 0 else None,
            "jaccard": float(pairwise["X1-scale2"]["B0-v2-scale2"]["jaccard"]),
        }
    return {
        "definition": "tập mẫu bị sai ở cả 3/3 seed tại threshold dev tương ứng",
        "set_sizes": sizes,
        "pairwise": pairwise,
        "highlights": highlights,
    }


def compute_hard_samples(
    files: Sequence[str],
    speakers: Sequence[str],
    utt_types: Sequence[str],
    error_sets: dict[str, set[int]],
    runs_by_key: dict[tuple[str, int, str], dict[str, Any]],
    *,
    max_list: int = HARD_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Tập mẫu sai ở mọi seed của cả X1, X1R và X1 ×2 (9/9 lượt)."""
    target_systems = (("X1", "original"), ("X1R", "lowpass_7k"), ("X1-scale2", "original"))
    for fam, _ in target_systems:
        require(fam in error_sets, f"Thiếu tập lỗi 3/3 seed của {fam} để tìm mẫu khó.")
    hard_indices = sorted(error_sets["X1"] & error_sets["X1R"] & error_sets["X1-scale2"])

    utt_counts = {utt: 0 for utt in UTT_TYPES}
    spk_counts: dict[str, int] = {}
    for idx in hard_indices:
        utt = utt_types[idx]
        utt_counts[utt] = utt_counts.get(utt, 0) + 1
        spk = speakers[idx]
        spk_counts[spk] = spk_counts.get(spk, 0) + 1

    sorted_speakers = sorted(spk_counts.items(), key=lambda kv: (-kv[1], kv[0]))

    ordered_runs: list[dict[str, Any]] = []
    for fam, cond in target_systems:
        seeds = sorted(seed for (f, seed, c) in runs_by_key if f == fam and c == cond)
        for seed in seeds:
            ordered_runs.append(runs_by_key[(fam, seed, cond)])

    listed_samples: list[dict[str, Any]] = []
    for idx in hard_indices[:max_list]:
        scores_map = {run["model_id"]: float(run["scores"][idx]) for run in ordered_runs}
        listed_samples.append(
            {
                "file": files[idx],
                "speaker_id": speakers[idx],
                "utt_type": utt_types[idx],
                "scores": scores_map,
            }
        )

    return {
        "definition": "sai ở cả 3/3 seed của X1 (original), X1R (lowpass_7k) và X1-scale2 (original)",
        "count": len(hard_indices),
        "listed_count": len(listed_samples),
        "max_listed": max_list,
        "utt_type_distribution": utt_counts,
        "unique_speakers": len(spk_counts),
        "speaker_distribution": [{"speaker_id": spk, "count": cnt} for spk, cnt in sorted_speakers],
        "model_ids_in_order": [run["model_id"] for run in ordered_runs],
        "samples": listed_samples,
    }


def compute_raw_logit_quantiles(
    runs_for_system: Sequence[dict[str, Any]],
    utt_types: Sequence[str],
    quantiles: Sequence[int] = RAW_LOGIT_QUANTILES,
) -> dict[str, Any]:
    """Tính phân vị raw_logit theo utt_type sau khi gộp 3 seed."""
    utt_arr = np.asarray(utt_types, dtype=object)
    out: dict[str, Any] = {}
    for utt in UTT_TYPES:
        mask = utt_arr == utt
        if not bool(mask.any()):
            out[utt] = {"count_pooled": 0, "quantiles": {}}
            continue
        pooled = np.concatenate([run["raw_logits"][mask] for run in runs_for_system])
        q_vals = np.percentile(pooled, list(quantiles))
        entry: dict[str, Any] = {
            "count_pooled": int(pooled.size),
            "quantiles": {f"p{q}": float(val) for q, val in zip(quantiles, q_vals, strict=True)},
        }
        if utt == "replay":
            entry["descriptive_only"] = True
        out[utt] = entry
    return out


def compute_decision_flips(
    utt_types: Sequence[str],
    orig_scores: np.ndarray,
    cond_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Đếm số mẫu đổi quyết định so với original tại threshold dev, tách theo utt_type và chiều."""
    require(math.isfinite(threshold), "Threshold phải hữu hạn.")
    require(orig_scores.shape == cond_scores.shape and orig_scores.ndim == 1, "Score hai điều kiện phải cùng kích thước 1D.")
    require(len(utt_types) == int(orig_scores.size), "Độ dài utt_types không khớp số mẫu.")

    pred_orig = orig_scores >= float(threshold)
    pred_cond = cond_scores >= float(threshold)
    bf_to_sp = (~pred_orig) & pred_cond
    sp_to_bf = pred_orig & (~pred_cond)
    flipped = pred_orig != pred_cond

    utt_arr = np.asarray(utt_types, dtype=object)
    by_utt: dict[str, Any] = {}
    for utt in UTT_TYPES:
        mask = utt_arr == utt
        n = int(mask.sum())
        n_bf_sp = int((mask & bf_to_sp).sum())
        n_sp_bf = int((mask & sp_to_bf).sum())
        n_tot = int((mask & flipped).sum())
        entry: dict[str, Any] = {
            "samples": n,
            "total_flips": n_tot,
            "bonafide_to_spoof": n_bf_sp,
            "spoof_to_bonafide": n_sp_bf,
            "flip_rate": float(n_tot / n) if n > 0 else None,
        }
        if utt == "replay":
            entry["descriptive_only"] = True
        by_utt[utt] = entry

    return {
        "samples": int(orig_scores.size),
        "total_flips": int(flipped.sum()),
        "bonafide_to_spoof": int(bf_to_sp.sum()),
        "spoof_to_bonafide": int(sp_to_bf.sum()),
        "flip_rate": float(flipped.sum() / orig_scores.size),
        "by_utt_type": by_utt,
    }


def compute_audio_features_for_waveform(
    raw_waveform: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Tính duration_s, edge_silence_s, noise_floor_db, silence_ratio trên waveform gốc sau peak, trước crop."""
    raw_arr = np.asarray(raw_waveform, dtype=np.float32)
    require(raw_arr.ndim == 1 and raw_arr.size > 0, "Waveform phải là mảng 1D khác rỗng.")
    require(bool(np.isfinite(raw_arr).all()), "Waveform chứa giá trị không hữu hạn.")

    tensor_raw = torch.from_numpy(np.array(raw_arr, dtype=np.float32, copy=True))
    base_full = apply_amplitude_policy(tensor_raw, "peak").waveform.numpy()
    original_len = int(base_full.size)
    duration_s = float(original_len / sample_rate)

    energies_db = sc01.compute_frame_energies_db(base_full)
    max_energy_db = float(np.max(energies_db))
    silent = energies_db < (max_energy_db - SILENCE_OFFSET_DB)
    if bool(silent.all()) or max_energy_db <= SILENCE_MAX_DB_FLOOR:
        edge_silence_samples = original_len
    else:
        first_active = int(np.argmin(silent))
        last_active = int(silent.size - 1 - np.argmin(silent[::-1]))
        start_sample = first_active * FRAME_HOP
        end_sample = original_len if last_active == silent.size - 1 else last_active * FRAME_HOP + FRAME_LEN
        if end_sample - start_sample < FRAME_LEN:
            edge_silence_samples = original_len
        else:
            edge_silence_samples = original_len - (end_sample - start_sample)

    edge_silence_s = float(edge_silence_samples / sample_rate)
    noise_floor_db = float(np.percentile(energies_db, 10) - max_energy_db)
    silence_ratio = float(edge_silence_s / duration_s)

    out = {
        "duration_s": duration_s,
        "edge_silence_s": edge_silence_s,
        "noise_floor_db": noise_floor_db,
        "silence_ratio": silence_ratio,
    }
    for key, val in out.items():
        require(math.isfinite(val), f"Đặc trưng {key} không hữu hạn: {val}")
    return out


def read_dev_manifest(
    manifest_path: Path,
    expected_sha: str | None = DEV_MANIFEST_SHA256,
    opened_paths: list[str] | None = None,
) -> tuple[list[dict[str, str]], str]:
    """Đọc và kiểm tra manifest closed_dev_full_v1."""
    reject_test_path(manifest_path)
    require(manifest_path.is_file(), f"Không tìm thấy manifest dev: {manifest_path}")
    actual_sha = sha256_file(manifest_path)
    if opened_paths is not None:
        opened_paths.append(relpath(manifest_path))
    if expected_sha is not None:
        require(actual_sha == expected_sha, f"Checksum manifest dev-full không khớp: {actual_sha} != {expected_sha}")
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(bool(rows) and {r["split"] for r in rows} == {"closed_dev"}, "Chỉ chấp nhận manifest split closed_dev.")
    require(len(rows) == EXPECTED_DEV_SAMPLES, f"Manifest dev-full phải có {EXPECTED_DEV_SAMPLES} mẫu, nhận được {len(rows)}.")
    require(len({r["file"] for r in rows}) == len(rows), "Manifest dev-full có file trùng.")
    return rows, actual_sha


def _write_feature_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(FEATURE_CSV_COLUMNS))
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_feature_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        require(tuple(reader.fieldnames or ()) == FEATURE_CSV_COLUMNS, f"Schema CSV cache không khớp: {reader.fieldnames}")
        for raw in reader:
            parsed: dict[str, Any] = {
                "file": raw["file"],
                "speaker_id": raw["speaker_id"],
                "utt_type": raw["utt_type"],
                "binary_label": int(raw["binary_label"]),
                "shard": raw["shard"],
                "num_samples": int(raw["num_samples"]),
            }
            for col in DEV_FEATURES:
                val = float(raw[col])
                require(math.isfinite(val), f"Giá trị không hữu hạn trong cache CSV ({col}) cho {raw['file']}.")
                parsed[col] = val
            rows.append(parsed)
    return rows


def load_or_extract_dev_features(
    manifest_path: Path,
    artifact_dir: Path,
    audio_config_path: Path,
    cache_dir: Path,
    opened_paths: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bước 4 (D1): Mở dev artifact, kiểm SHA, trích hoặc dùng lại cache đặc trưng audio."""
    reject_test_path(manifest_path)
    reject_test_path(artifact_dir)
    reject_test_path(audio_config_path)
    reject_test_path(cache_dir)

    manifest_rows, manifest_sha = read_dev_manifest(manifest_path, DEV_MANIFEST_SHA256, opened_paths)
    files_sha = file_list_sha([r["file"] for r in manifest_rows])

    require(artifact_dir.is_dir(), f"Không tìm thấy thư mục dev artifact: {artifact_dir}")
    meta_path = artifact_dir / "metadata.json"
    index_path = artifact_dir / "index.csv"
    wave_path = artifact_dir / "waveforms.f32"
    reject_test_path(meta_path)
    reject_test_path(index_path)
    reject_test_path(wave_path)

    metadata = load_json(meta_path)
    require(metadata.get("split") == "closed_dev", "Artifact dev không phải split closed_dev.")
    require(metadata.get("target_sample_rate") == SAMPLE_RATE, "Sample rate artifact phải là 16000 Hz.")
    require(metadata.get("source_manifest_sha256") == manifest_sha, "metadata.source_manifest_sha256 lệch manifest dev.")

    metadata_sha = sha256_file(meta_path)
    index_sha = sha256_file(index_path)
    wave_sha = sha256_file(wave_path)
    audio_cfg_sha = sha256_file(audio_config_path)
    if opened_paths is not None:
        opened_paths.extend([relpath(meta_path), relpath(index_path), relpath(audio_config_path)])

    require(index_sha == metadata["index_sha256"], "SHA index.csv lệch metadata dev artifact.")
    require(wave_sha == metadata["waveforms_sha256"], "SHA waveforms.f32 lệch metadata dev artifact.")

    cache_csv = cache_dir / "dev_audio_features.csv"
    cache_meta = cache_dir / "dev_audio_features.meta.json"
    expected_identity = {
        "files_sha256": files_sha,
        "manifest_sha256": manifest_sha,
        "metadata_sha256": metadata_sha,
        "index_sha256": index_sha,
        "waveforms_sha256": wave_sha,
        "audio_config_sha256": audio_cfg_sha,
        "samples": EXPECTED_DEV_SAMPLES,
        "shards": EXPECTED_DEV_SHARDS,
        "feature_columns": list(DEV_FEATURES),
    }

    started = time.perf_counter()
    if cache_csv.is_file() and cache_meta.is_file():
        saved_meta = load_json(cache_meta)
        if (
            saved_meta.get("identity") == expected_identity
            and saved_meta.get("csv_sha256") == sha256_file(cache_csv)
        ):
            cached_rows = _read_feature_csv(cache_csv)
            if (
                len(cached_rows) == len(manifest_rows)
                and file_list_sha([r["file"] for r in cached_rows]) == files_sha
            ):
                elapsed = time.perf_counter() - started
                if opened_paths is not None:
                    opened_paths.append(relpath(cache_csv))
                print(
                    f"[D1] Dùng lại cache đặc trưng dev ({len(cached_rows)} mẫu, {elapsed:.2f}s): {relpath(cache_csv)}",
                    flush=True,
                )
                return cached_rows, {
                    "cache_reused": True,
                    "cache_csv": relpath(cache_csv),
                    "cache_csv_sha256": saved_meta["csv_sha256"],
                    "files_sha256": files_sha,
                    "elapsed_seconds": float(elapsed),
                    "inputs": expected_identity,
                }

    # Mở artifact closed_dev (không dùng allow_test)
    dataset = PackedManifestDataset(artifact_dir, training=False, seed=2026, amplitude_policy="peak")
    if opened_paths is not None:
        opened_paths.append(relpath(wave_path))
    extracted_rows: list[dict[str, Any]] = []
    try:
        require(len(dataset) == EXPECTED_DEV_SAMPLES, f"Packed dev phải có {EXPECTED_DEV_SAMPLES} mẫu, nhận được {len(dataset)}.")
        actual_shards = len({r.shard for r in dataset.records})
        require(actual_shards == EXPECTED_DEV_SHARDS, f"Packed dev phải có {EXPECTED_DEV_SHARDS} shard, nhận được {actual_shards}.")
        for rec, mrow in zip(dataset.records, manifest_rows, strict=True):
            require(
                (rec.file, rec.speaker_id, rec.utt_type, rec.binary_label)
                == (mrow["file"], mrow["speaker_id"], mrow["utt_type"], int(mrow["binary_label"])),
                f"Packed dev lệch manifest tại {rec.file}.",
            )
            start = rec.offset_samples
            stop = start + rec.num_samples
            raw_wave = np.asarray(dataset._waveforms[start:stop], dtype="<f4")
            feats = compute_audio_features_for_waveform(raw_wave, sample_rate=SAMPLE_RATE)
            extracted_rows.append(
                {
                    "file": rec.file,
                    "speaker_id": rec.speaker_id,
                    "utt_type": rec.utt_type,
                    "binary_label": rec.binary_label,
                    "shard": rec.shard,
                    "num_samples": rec.num_samples,
                    **feats,
                }
            )
            if len(extracted_rows) % 10_000 == 0 or len(extracted_rows) == EXPECTED_DEV_SAMPLES:
                print(
                    f"[D1] Đã trích đặc trưng dev {len(extracted_rows)}/{EXPECTED_DEV_SAMPLES} ({time.perf_counter() - started:.2f}s).",
                    flush=True,
                )
    finally:
        dataset.close()

    _write_feature_csv(cache_csv, extracted_rows)
    csv_sha = sha256_file(cache_csv)
    atomic_json(
        cache_meta,
        {
            "version": 1,
            "identity": expected_identity,
            "csv_sha256": csv_sha,
            "created_utc": utc_now(),
        },
    )
    elapsed = time.perf_counter() - started
    print(f"[D1] Hoàn tất trích đặc trưng dev 38.777 mẫu trong {elapsed:.2f}s -> {relpath(cache_csv)}", flush=True)
    return extracted_rows, {
        "cache_reused": False,
        "cache_csv": relpath(cache_csv),
        "cache_csv_sha256": csv_sha,
        "files_sha256": files_sha,
        "elapsed_seconds": float(elapsed),
        "inputs": expected_identity,
    }


def summarize_features_by_utt_type(feature_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Tính trung vị, IQR và các phân bố đặc trưng theo utt_type trên dev."""
    by_utt: dict[str, Any] = {}
    for utt in UTT_TYPES:
        sub = [r for r in feature_rows if r["utt_type"] == utt]
        feat_stats: dict[str, Any] = {}
        for feat in DEV_FEATURES:
            vals = np.asarray([float(r[feat]) for r in sub], dtype=np.float64)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            feat_stats[feat] = {
                "median": float(q50),
                "iqr": float(q75 - q25),
                "p25": float(q25),
                "p75": float(q75),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "nonzero_count": int((vals > 0.0).sum()) if feat in ("edge_silence_s", "silence_ratio") else None,
            }
        entry: dict[str, Any] = {"count": len(sub), "features": feat_stats}
        if utt == "replay":
            entry["descriptive_only"] = True
        by_utt[utt] = entry
    return by_utt


def load_dev_scores_from_registry(
    registry_by_id: dict[str, dict[str, Any]],
    families: Sequence[str],
    manifest_rows: Sequence[dict[str, str]],
    opened_paths: list[str] | None = None,
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    """Nạp score dev-full đã lưu trong source_report cho các họ mô hình được chọn."""
    selected: dict[tuple[str, int], dict[str, Any]] = {}
    inputs_meta: list[dict[str, Any]] = []
    family_set = set(families)

    for entry in sorted(registry_by_id.values(), key=lambda e: (str(e["family"]), int(e["training_seed"]))):
        fam = str(entry["family"])
        if fam not in family_set:
            continue
        mid = str(entry["model_id"])
        seed = int(entry["training_seed"])
        src_path = ROOT / str(entry["source_report"])
        reject_test_path(src_path)
        require(src_path.is_file(), f"Thiếu source_report cho {mid}: {src_path}")
        src_sha = sha256_file(src_path)
        if "source_report_sha256" in entry:
            require(src_sha == entry["source_report_sha256"], f"SHA source_report lệch registry cho {mid}.")

        src_report = load_json(src_path)
        if opened_paths is not None:
            opened_paths.append(relpath(src_path))
        best = src_report["controller"]["best"]
        dev = best["development"]
        require(
            best["generation"] == entry["generation"] and dev["decision_threshold"] == entry["decision_threshold"],
            f"generation hoặc decision_threshold trong source_report lệch registry cho {mid}.",
        )
        recs = dev["records"]
        require(len(recs) == len(manifest_rows), f"source_report thiếu bản ghi dev-full cho {mid}.")
        scores = np.empty(len(recs), dtype=np.float64)
        for idx, (rec, mrow) in enumerate(zip(recs, manifest_rows, strict=True)):
            require(
                (rec["file"], rec["speaker_id"], rec["utt_type"], int(rec["label"]))
                == (mrow["file"], mrow["speaker_id"], mrow["utt_type"], int(mrow["binary_label"])),
                f"Bản ghi dev trong source_report lệch manifest cho {mid} tại vị trí {idx}.",
            )
            sc = float(rec["score"])
            require(math.isfinite(sc), f"Score dev không hữu hạn cho {mid} tại vị trí {idx}.")
            scores[idx] = sc

        selected[(fam, seed)] = {
            "model_id": mid,
            "family": fam,
            "training_seed": seed,
            "decision_threshold": float(entry["decision_threshold"]),
            "source_report": relpath(src_path),
            "source_report_sha256": src_sha,
            "scores": scores,
        }
        inputs_meta.append(
            {
                "model_id": mid,
                "family": fam,
                "training_seed": seed,
                "path": relpath(src_path),
                "sha256": src_sha,
            }
        )
    return selected, inputs_meta


def compute_quartile_error_rates(values: np.ndarray, errors: np.ndarray) -> dict[str, Any]:
    """Chia thành 4 nhóm theo tứ phân vị (<=Q1, (Q1,Q2], (Q2,Q3], >Q3) và tính tỷ lệ lỗi mỗi nhóm."""
    require(values.shape == errors.shape and values.ndim == 1 and values.size > 0, "Dữ liệu chia tứ phân vị không hợp lệ.")
    q25, q50, q75 = [float(v) for v in np.percentile(values, [25, 50, 75])]
    masks = (
        ("Q1", "≤ p25", values <= q25),
        ("Q2", "(p25, p50]", (values > q25) & (values <= q50)),
        ("Q3", "(p50, p75]", (values > q50) & (values <= q75)),
        ("Q4", "> p75", values > q75),
    )
    bins: list[dict[str, Any]] = []
    for name, rule, mask in masks:
        cnt = int(mask.sum())
        err_cnt = int(errors[mask].sum()) if cnt > 0 else 0
        rate = (err_cnt / cnt) if cnt > 0 else None
        bins.append(
            {
                "quartile": name,
                "rule": rule,
                "count": cnt,
                "errors": err_cnt,
                "error_rate": float(rate) if rate is not None else None,
                "value_min": float(np.min(values[mask])) if cnt > 0 else None,
                "value_max": float(np.max(values[mask])) if cnt > 0 else None,
            }
        )
    return {
        "cutpoints": {"p25": q25, "p50": q50, "p75": q75},
        "total_samples": int(values.size),
        "total_errors": int(errors.sum()),
        "bins": bins,
    }


def _aggregate_quartile_across_seeds(per_seed_results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Tổng hợp TB ± SD tỷ lệ lỗi theo từng nhóm tứ phân vị qua 3 seed."""
    seeds = sorted(per_seed_results)
    first_bins = per_seed_results[seeds[0]]["bins"]
    summary: list[dict[str, Any]] = []
    for idx, b0 in enumerate(first_bins):
        rates = [per_seed_results[s]["bins"][idx]["error_rate"] for s in seeds]
        if all(r is not None for r in rates):
            valid = [float(r) for r in rates if r is not None]
            mean_r, sd_r = mean_and_sd(valid)
        else:
            mean_r, sd_r = None, None
        summary.append(
            {
                "quartile": b0["quartile"],
                "rule": b0["rule"],
                "count": b0["count"],
                "value_min": b0["value_min"],
                "value_max": b0["value_max"],
                "error_rate_mean": mean_r,
                "error_rate_sd": sd_r,
            }
        )
    return summary


def compute_t1_analysis(
    runs_by_key: dict[tuple[str, int, str], dict[str, Any]],
    sample_meta: dict[str, Any],
) -> dict[str, Any]:
    """Thực hiện toàn bộ phần T1 (a..f) cho 6 hệ thống chính trên test-full."""
    files: list[str] = sample_meta["files"]
    labels: np.ndarray = sample_meta["labels"]
    speakers: list[str] = sample_meta["speakers"]
    utt_types: list[str] = sample_meta["utt_types"]

    t1a_systems: dict[str, Any] = {}
    t1b_systems: dict[str, Any] = {}
    t1c_systems: dict[str, Any] = {}
    t1f_systems: dict[str, Any] = {}
    error_sets_3of3: dict[str, set[int]] = {}

    for family, condition in MAIN_SYSTEMS:
        seeds = sorted(seed for (fam, seed, cond) in runs_by_key if fam == family and cond == condition)
        require(len(seeds) == 3, f"Hệ thống ({family}, {condition}) phải có đủ 3 seed, nhận được: {seeds}")
        sys_runs = [runs_by_key[(family, seed, condition)] for seed in seeds]

        # T1a
        t1a_by_seed: dict[str, Any] = {}
        for run in sys_runs:
            t1a_by_seed[str(run["training_seed"])] = {
                "model_id": run["model_id"],
                **compute_utt_type_error_rates(labels, utt_types, run["scores"], run["decision_threshold"]),
            }
        t1a_summary: dict[str, Any] = {}
        for utt in UTT_TYPES:
            vals = [float(t1a_by_seed[str(s)]["by_utt_type"][utt]["error_rate"]) for s in seeds]
            m, sd = mean_and_sd(vals)
            t1a_summary[utt] = {
                "mean": m,
                "sd": sd,
                "metric_name": "fpr" if utt == "bonafide" else "miss_rate",
                **({"descriptive_only": True} if utt == "replay" else {}),
            }
        fpr_m, fpr_sd = mean_and_sd([float(t1a_by_seed[str(s)]["overall_fpr"]) for s in seeds])
        fnr_m, fnr_sd = mean_and_sd([float(t1a_by_seed[str(s)]["overall_fnr"]) for s in seeds])
        t1a_systems[family] = {
            "family": family,
            "condition": condition,
            "by_seed": t1a_by_seed,
            "summary": {
                "overall_fpr": {"mean": fpr_m, "sd": fpr_sd},
                "overall_fnr": {"mean": fnr_m, "sd": fnr_sd},
                "by_utt_type": t1a_summary,
            },
        }

        # T1b + T1c masks
        err_masks: dict[int, np.ndarray] = {}
        t1b_by_seed: dict[str, Any] = {}
        pooled_errors_per_sample = np.zeros(len(files), dtype=np.int64)
        for run in sys_runs:
            seed = int(run["training_seed"])
            mask = compute_error_mask(labels, run["scores"], run["decision_threshold"])
            err_masks[seed] = mask
            pooled_errors_per_sample += mask.astype(np.int64)
            spk_stats = compute_speaker_error_stats(speakers, utt_types, mask)
            # Bỏ per_speaker đầy đủ khỏi by_seed để JSON gọn; giữ thống kê và top_10
            t1b_by_seed[str(seed)] = {
                "model_id": run["model_id"],
                "total_speakers": spk_stats["total_speakers"],
                "total_errors": spk_stats["total_errors"],
                "speakers_with_errors": spk_stats["speakers_with_errors"],
                "top_10pct_speaker_count": spk_stats["top_10pct_speaker_count"],
                "top_10pct_errors": spk_stats["top_10pct_errors"],
                "top_10pct_error_share": spk_stats["top_10pct_error_share"],
                "speaker_error_rate_quantiles": spk_stats["speaker_error_rate_quantiles"],
                "top_10_speakers": spk_stats["top_10_speakers"],
                "per_speaker": spk_stats["per_speaker"],
            }

        # Gộp 3 seed cho thống kê người nói mức hệ thống (3 lượt mỗi mẫu)
        pooled_speakers = speakers * 3
        pooled_utts = utt_types * 3
        pooled_errors = np.concatenate([err_masks[s] for s in seeds])
        pooled_spk = compute_speaker_error_stats(pooled_speakers, pooled_utts, pooled_errors)

        spk_cnt_m, spk_cnt_sd = mean_and_sd([float(t1b_by_seed[str(s)]["speakers_with_errors"]) for s in seeds])
        top10_share_m, top10_share_sd = mean_and_sd([float(t1b_by_seed[str(s)]["top_10pct_error_share"]) for s in seeds])
        t1b_systems[family] = {
            "family": family,
            "condition": condition,
            "top_10pct_rule": pooled_spk["top_10pct_rule"],
            "by_seed": t1b_by_seed,
            "seed_mean_sd": {
                "speakers_with_errors": {"mean": spk_cnt_m, "sd": spk_cnt_sd},
                "top_10pct_error_share": {"mean": top10_share_m, "sd": top10_share_sd},
            },
            "pooled_3_seeds": {
                "total_speakers": pooled_spk["total_speakers"],
                "total_errors": pooled_spk["total_errors"],
                "speakers_with_errors": pooled_spk["speakers_with_errors"],
                "top_10pct_speaker_count": pooled_spk["top_10pct_speaker_count"],
                "top_10pct_errors": pooled_spk["top_10pct_errors"],
                "top_10pct_error_share": pooled_spk["top_10pct_error_share"],
                "speaker_error_rate_quantiles": pooled_spk["speaker_error_rate_quantiles"],
                "top_10_speakers": pooled_spk["top_10_speakers"],
            },
        }

        # T1c
        stab, all3 = compute_seed_stability(utt_types, err_masks)
        t1c_systems[family] = {"family": family, "condition": condition, **stab}
        error_sets_3of3[family] = all3

        # T1f
        t1f_systems[family] = {
            "family": family,
            "condition": condition,
            "by_utt_type": compute_raw_logit_quantiles(sys_runs, utt_types),
        }

    t1d = compute_system_overlap(error_sets_3of3)
    t1e = compute_hard_samples(files, speakers, utt_types, error_sets_3of3, runs_by_key, max_list=HARD_SAMPLE_LIMIT)
    return {
        "t1a_utt_type_error_rates": t1a_systems,
        "t1b_speaker_errors": t1b_systems,
        "t1c_seed_stability": t1c_systems,
        "t1d_system_overlap": t1d,
        "t1e_hard_samples": t1e,
        "t1f_raw_logit_quantiles": t1f_systems,
    }


def compute_t2_analysis(
    runs_by_key: dict[tuple[str, int, str], dict[str, Any]],
    sample_meta: dict[str, Any],
) -> dict[str, Any]:
    """Phần T2 (chỉ mô tả): đếm số mẫu đổi quyết định so với original ở các điều kiện band-limit."""
    utt_types: list[str] = sample_meta["utt_types"]
    families_out: dict[str, Any] = {}

    for family in BAND_LIMIT_FAMILIES:
        seeds = sorted({seed for (fam, seed, _) in runs_by_key if fam == family})
        require(len(seeds) == 3, f"Thiếu 3 seed band-limit cho {family}: {seeds}")
        by_condition: dict[str, Any] = {}
        for cond in BAND_LIMIT_CONDITIONS:
            by_seed: dict[str, Any] = {}
            for seed in seeds:
                orig = runs_by_key[(family, seed, "original")]
                c_run = runs_by_key[(family, seed, cond)]
                flips = compute_decision_flips(utt_types, orig["scores"], c_run["scores"], orig["decision_threshold"])
                by_seed[str(seed)] = {"model_id": orig["model_id"], "threshold": orig["decision_threshold"], **flips}

            tot_m, tot_sd = mean_and_sd([float(by_seed[str(s)]["total_flips"]) for s in seeds])
            bf_sp_m, bf_sp_sd = mean_and_sd([float(by_seed[str(s)]["bonafide_to_spoof"]) for s in seeds])
            sp_bf_m, sp_bf_sd = mean_and_sd([float(by_seed[str(s)]["spoof_to_bonafide"]) for s in seeds])
            utt_summary: dict[str, Any] = {}
            for utt in UTT_TYPES:
                u_tot_m, u_tot_sd = mean_and_sd([float(by_seed[str(s)]["by_utt_type"][utt]["total_flips"]) for s in seeds])
                u_bs_m, u_bs_sd = mean_and_sd([float(by_seed[str(s)]["by_utt_type"][utt]["bonafide_to_spoof"]) for s in seeds])
                u_sb_m, u_sb_sd = mean_and_sd([float(by_seed[str(s)]["by_utt_type"][utt]["spoof_to_bonafide"]) for s in seeds])
                utt_summary[utt] = {
                    "total_flips": {"mean": u_tot_m, "sd": u_tot_sd},
                    "bonafide_to_spoof": {"mean": u_bs_m, "sd": u_bs_sd},
                    "spoof_to_bonafide": {"mean": u_sb_m, "sd": u_sb_sd},
                    **({"descriptive_only": True} if utt == "replay" else {}),
                }
            by_condition[cond] = {
                "by_seed": by_seed,
                "summary": {
                    "total_flips": {"mean": tot_m, "sd": tot_sd},
                    "bonafide_to_spoof": {"mean": bf_sp_m, "sd": bf_sp_sd},
                    "spoof_to_bonafide": {"mean": sp_bf_m, "sd": sp_bf_sd},
                    "by_utt_type": utt_summary,
                },
            }
        families_out[family] = by_condition

    return {
        "note": "test-full, band-limit chỉ mô tả; không dùng để chọn mô hình, threshold hoặc suy nhân quả tuyệt đối (D031, D032 mục 6).",
        "families": families_out,
    }


def compute_d2_analysis(
    feature_rows: Sequence[dict[str, Any]],
    dev_runs: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    """Phần D2: tỷ lệ lỗi trên dev-full theo tứ phân vị đặc trưng, riêng trong bonafide và VC."""
    utt_arr = np.asarray([r["utt_type"] for r in feature_rows], dtype=object)
    labels = np.asarray([int(r["binary_label"]) for r in feature_rows], dtype=np.int64)
    bf_mask = utt_arr == "bonafide"
    vc_mask = utt_arr == "voice_conversion"
    feature_arrays = {feat: np.asarray([float(r[feat]) for r in feature_rows], dtype=np.float64) for feat in DEV_FEATURES}

    families_out: dict[str, Any] = {}
    for family in D2_FAMILIES:
        seeds = sorted(seed for (fam, seed) in dev_runs if fam == family)
        require(len(seeds) == 3, f"Thiếu 3 seed dev cho {family}: {seeds}")
        fam_block: dict[str, Any] = {}
        for cls_name, cls_mask in (("bonafide", bf_mask), ("voice_conversion", vc_mask)):
            cls_labels = labels[cls_mask]
            cls_block: dict[str, Any] = {}
            for feat in DEV_FEATURES:
                feat_vals = feature_arrays[feat][cls_mask]
                by_seed: dict[str, Any] = {}
                for seed in seeds:
                    run = dev_runs[(family, seed)]
                    cls_scores = run["scores"][cls_mask]
                    cls_errors = compute_error_mask(cls_labels, cls_scores, run["decision_threshold"])
                    by_seed[str(seed)] = {
                        "model_id": run["model_id"],
                        "threshold": run["decision_threshold"],
                        **compute_quartile_error_rates(feat_vals, cls_errors),
                    }
                cls_block[feat] = {
                    "by_seed": by_seed,
                    "summary": _aggregate_quartile_across_seeds(by_seed),
                }
            fam_block[cls_name] = cls_block
        families_out[family] = fam_block

    return {
        "binning_rule": "Tứ phân vị tính riêng trong từng lớp (bonafide, voice_conversion): Q1 <= p25, Q2 (p25, p50], Q3 (p50, p75], Q4 > p75.",
        "families": families_out,
    }


def _pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{100.0 * val:.{digits}f}%"


def _pct_msd(mean_val: float | None, sd_val: float | None, digits: int = 2) -> str:
    if mean_val is None:
        return "—"
    if sd_val is None:
        return _pct(mean_val, digits)
    return f"{100.0 * mean_val:.{digits}f}% ± {100.0 * sd_val:.{digits}f}"


def _num_msd(mean_val: float | None, sd_val: float | None, digits: int = 1) -> str:
    if mean_val is None:
        return "—"
    if sd_val is None:
        return f"{mean_val:.{digits}f}"
    return f"{mean_val:.{digits}f} ± {sd_val:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    """Xuất báo cáo Markdown đầy đủ các mục T1a–f, T2, D1, D2 và Giới hạn."""
    val = report["validation"]
    scope = report["data_scope"]
    t1 = report["T1"]
    t2 = report["T2"]
    d1 = report["D1"]
    d2 = report["D2"]

    lines: list[str] = [
        "# ERR-01 — Phân tích lỗi hậu nghiệm theo utt_type, người nói và đặc trưng audio",
        "",
        f"- **Tính chất:** Phân tích hậu nghiệm mô tả (`{report['analysis_type']}`), không dùng để chọn mô hình hay đổi threshold (D032).",
        f"- **Thời điểm tạo (UTC):** `{report['created_utc']}`.",
        f"- **Phạm vi dữ liệu (`{scope['snapshot']}`):**",
        f"  - `test-full`: **{scope['test']['samples']:,}** mẫu / **{scope['test']['shards']}** shard / **{scope['test']['speakers']}** người nói (chỉ đọc từ 36 file score trong `reports/test_scoring/`).".replace(",", "."),
        f"  - `dev-full`: **{scope['dev']['samples']:,}** mẫu / **{scope['dev']['shards']}** shard / **{scope['dev']['speakers']}** người nói (`closed_dev_full_v1`).".replace(",", "."),
        f"- **Bảng EER tổng hợp và CI ghép cặp:** Xem [test_results_v1.md](test_results_v1.md) và [test_results_v1.json](test_results_v1.json) (không chép lại trong báo cáo này).",
        f"- **Kiểm tra đầu vào và đối chiếu FPR/FNR:** Đạt 36/36 file score (`complete=true`, 30.698 mẫu, SHA khớp registry, danh sách file đồng nhất); đối chiếu `{val['fpr_fnr_crosscheck']['checked_total_runs']}` lượt với `test_results_v1.json` cho `max |ΔFPR| = {val['fpr_fnr_crosscheck']['max_abs_fpr_diff']:.3e}`, `max |ΔFNR| = {val['fpr_fnr_crosscheck']['max_abs_fnr_diff']:.3e}` (≤ `1e-12`).",
        "",
        "## T1a. Tỷ lệ lỗi theo utt_type tại threshold dev (TB ± SD qua 3 seed, test-full)",
        "",
        "> Ghi chú: Replay (120 mẫu trên test-full) chỉ mang tính mô tả (D032 mục 5).",
        "",
        "| Hệ thống | Điều kiện | FPR bonafide | Bỏ sót VC | Bỏ sót AP | Bỏ sót Replay (mô tả) | FNR chung (spoof) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for fam, cond in MAIN_SYSTEMS:
        sys_block = t1["t1a_utt_type_error_rates"][fam]["summary"]
        bu = sys_block["by_utt_type"]
        lines.append(
            f"| {SYSTEM_LABELS[fam]} | {cond} | "
            f"{_pct_msd(bu['bonafide']['mean'], bu['bonafide']['sd'])} | "
            f"{_pct_msd(bu['voice_conversion']['mean'], bu['voice_conversion']['sd'])} | "
            f"{_pct_msd(bu['adversarial_attack']['mean'], bu['adversarial_attack']['sd'])} | "
            f"{_pct_msd(bu['replay']['mean'], bu['replay']['sd'])} | "
            f"{_pct_msd(sys_block['overall_fnr']['mean'], sys_block['overall_fnr']['sd'])} |"
        )

    lines.extend(["", "### Chi tiết T1a theo từng seed", "", "| Model ID | Điều kiện | Threshold dev | FPR bonafide | Bỏ sót VC | Bỏ sót AP | Bỏ sót Replay (mô tả) | FNR chung |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for fam, _ in MAIN_SYSTEMS:
        for seed_str, item in t1["t1a_utt_type_error_rates"][fam]["by_seed"].items():
            bu = item["by_utt_type"]
            lines.append(
                f"| {item['model_id']} | {t1['t1a_utt_type_error_rates'][fam]['condition']} | {item['threshold']:.6g} | "
                f"{_pct(bu['bonafide']['error_rate'])} | {_pct(bu['voice_conversion']['error_rate'])} | "
                f"{_pct(bu['adversarial_attack']['error_rate'])} | {_pct(bu['replay']['error_rate'])} | "
                f"{_pct(item['overall_fnr'])} |"
            )

    lines.extend(
        [
            "",
            "## T1b. Phân tích lỗi theo người nói (171 người nói, test-full)",
            "",
            "> Quy tắc top 10%: `top_k = max(1, ceil(0.10 * 171)) = 18` người nói có nhiều lỗi nhất.",
            "",
            "| Hệ thống | Số người nói có ≥ 1 lỗi (TB ± SD / gộp 3 seed) | Tỷ trọng lỗi của top 10% người nói (TB ± SD / gộp) | Trung vị tỷ lệ lỗi/người nói (gộp) | P90 / Max tỷ lệ lỗi/người nói (gộp) |",
            "|---|---|---|---|---|",
        ]
    )
    for fam, _ in MAIN_SYSTEMS:
        sb = t1["t1b_speaker_errors"][fam]
        msd = sb["seed_mean_sd"]
        pooled = sb["pooled_3_seeds"]
        q = pooled["speaker_error_rate_quantiles"]
        lines.append(
            f"| {SYSTEM_LABELS[fam]} | "
            f"{_num_msd(msd['speakers_with_errors']['mean'], msd['speakers_with_errors']['sd'])} / {pooled['speakers_with_errors']} | "
            f"{_pct_msd(msd['top_10pct_error_share']['mean'], msd['top_10pct_error_share']['sd'])} / {_pct(pooled['top_10pct_error_share'])} | "
            f"{_pct(q['median'])} | {_pct(q['p90'])} / {_pct(q['max'])} |"
        )

    lines.extend(["", "### Top 10 người nói nhiều lỗi nhất (gộp 3 seed mỗi hệ thống)", ""])
    for fam, _ in MAIN_SYSTEMS:
        pooled = t1["t1b_speaker_errors"][fam]["pooled_3_seeds"]
        lines.extend(
            [
                f"#### {SYSTEM_LABELS[fam]} (tổng lỗi gộp 3 seed: {pooled['total_errors']:,})".replace(",", "."),
                "",
                "| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |",
                "|---:|---|---:|---:|---:|---|",
            ]
        )
        for rank, spk in enumerate(pooled["top_10_speakers"], start=1):
            parts = [
                f"{utt}={spk['by_utt_type'][utt]['errors']}/{spk['by_utt_type'][utt]['samples']}"
                for utt in UTT_TYPES
                if utt in spk["by_utt_type"]
            ]
            lines.append(
                f"| {rank} | `{spk['speaker_id']}` | {spk['samples']} | {spk['errors']} | {_pct(spk['error_rate'])} | {', '.join(parts)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## T1c. Độ ổn định giữa 3 seed (số mẫu sai 1/3, 2/3, 3/3 seed)",
            "",
            "| Hệ thống | Đúng 3/3 (0 lỗi) | Sai 1/3 seed | Sai 2/3 seed | Sai cả 3/3 seed | Sai ≥ 1/3 seed | Sai 3/3 theo loại (BF / VC / AP / Replay) |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for fam, _ in MAIN_SYSTEMS:
        st = t1["t1c_seed_stability"][fam]
        bu = st["by_utt_type"]
        lines.append(
            f"| {SYSTEM_LABELS[fam]} | {st['0_of_3']:,} | {st['1_of_3']:,} | {st['2_of_3']:,} | {st['3_of_3']:,} | {st['at_least_1_of_3']:,} | "
            f"{bu['bonafide']['3_of_3']} / {bu['voice_conversion']['3_of_3']} / {bu['adversarial_attack']['3_of_3']} / {bu['replay']['3_of_3']} |".replace(",", ".")
        )

    ov = t1["t1d_system_overlap"]
    ov_names = [fam for fam, _ in MAIN_SYSTEMS]
    lines.extend(
        [
            "",
            "## T1d. Chồng lấn tập lỗi 3/3 seed giữa các hệ thống",
            "",
            "| Hệ thống A \\ B (Giao / Jaccard) | " + " | ".join(SYSTEM_LABELS[n] for n in ov_names) + " |",
            "|---|" + "|".join("---:" for _ in ov_names) + "|",
        ]
    )
    for a in ov_names:
        cells = []
        for b in ov_names:
            cell = ov["pairwise"][a][b]
            cells.append(f"{cell['intersection']} ({cell['jaccard']:.3f})")
        lines.append(f"| **{SYSTEM_LABELS[a]}** (n={ov['set_sizes'][a]}) | " + " | ".join(cells) + " |")

    hl = ov["highlights"]
    x1_b0 = hl.get("x1_in_b0_v2", {})
    x1s_b0s = hl.get("x1_scale2_in_b0_v2_scale2", {})
    lines.extend(
        [
            "",
            f"- **Tỷ lệ lỗi 3/3 seed của X1 nằm trong lỗi 3/3 seed của B0-v2:** {x1_b0.get('intersection')}/{x1_b0.get('x1_3of3_errors')} (**{_pct(x1_b0.get('fraction_x1_in_b0'))}**, Jaccard = {x1_b0.get('jaccard', 0.0):.4f}).",
            f"- **Tỷ lệ lỗi 3/3 seed của X1 ×2 nằm trong lỗi 3/3 seed của B0-v2 ×2:** {x1s_b0s.get('intersection')}/{x1s_b0s.get('x1_scale2_3of3_errors')} (**{_pct(x1s_b0s.get('fraction_x1_scale2_in_b0_scale2'))}**, Jaccard = {x1s_b0s.get('jaccard', 0.0):.4f}).",
        ]
    )

    hs = t1["t1e_hard_samples"]
    top_hard_spks = ", ".join(
        f"`{d['speaker_id']}` ({d['count']})" for d in hs["speaker_distribution"][:10]
    )
    lines.extend(
        [
            "",
            "## T1e. Mẫu khó (sai ở mọi seed của cả X1, X1R và X1 ×2)",
            "",
            f"- **Tổng số mẫu khó:** **{hs['count']}** mẫu trên **{hs['unique_speakers']}** người nói.",
            f"- **Phân bố theo utt_type:** bonafide={hs['utt_type_distribution'].get('bonafide', 0)}, voice_conversion={hs['utt_type_distribution'].get('voice_conversion', 0)}, adversarial_attack={hs['utt_type_distribution'].get('adversarial_attack', 0)}, replay={hs['utt_type_distribution'].get('replay', 0)} (mô tả).",
            f"- **Phân bố người nói (top 10):** {top_hard_spks}.",
            "",
            f"### Danh sách mẫu khó (hiển thị {hs['listed_count']}/{hs['count']} mẫu; xem đầy đủ 9 score từng mô hình trong JSON)",
            "",
            "| # | file | speaker_id | utt_type | X1 (2026/27/28) | X1R (2026/27/28) | X1 ×2 (2026/27/28) |",
            "|---:|---|---|---|---|---|---|",
        ]
    )
    mids = hs["model_ids_in_order"]
    for idx, sample in enumerate(hs["samples"], start=1):
        sc = sample["scores"]
        g1 = " / ".join(f"{sc[m]:.4g}" for m in mids[0:3])
        g2 = " / ".join(f"{sc[m]:.4g}" for m in mids[3:6])
        g3 = " / ".join(f"{sc[m]:.4g}" for m in mids[6:9])
        lines.append(f"| {idx} | `{sample['file']}` | `{sample['speaker_id']}` | {sample['utt_type']} | {g1} | {g2} | {g3} |")

    lines.extend(
        [
            "",
            "## T1f. Phân vị raw_logit theo utt_type (gộp 3 seed)",
            "",
            "| Hệ thống | utt_type | Số bản ghi (3 seed) | p5 | p25 | p50 (trung vị) | p75 | p95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fam, _ in MAIN_SYSTEMS:
        bu = t1["t1f_raw_logit_quantiles"][fam]["by_utt_type"]
        for utt in UTT_TYPES:
            item = bu[utt]
            q = item["quantiles"]
            utt_label = f"{utt} (mô tả)" if utt == "replay" else utt
            lines.append(
                f"| {SYSTEM_LABELS[fam]} | {utt_label} | {item['count_pooled']:,} | "
                f"{q['p5']:.3f} | {q['p25']:.3f} | {q['p50']:.3f} | {q['p75']:.3f} | {q['p95']:.3f} |".replace(",", ".")
            )

    lines.extend(
        [
            "",
            "## T2. Số mẫu đổi quyết định so với original dưới band-limit (chỉ mô tả, test-full)",
            "",
            f"> {t2['note']}",
            "",
            "| Hệ thống | Điều kiện | Tổng đổi QĐ (TB ± SD) | BF→Spoof (TB ± SD) | Spoof→BF (TB ± SD) | VC Spoof→BF | AP Spoof→BF | Replay (mô tả) tổng đổi |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fam in BAND_LIMIT_FAMILIES:
        for cond in BAND_LIMIT_CONDITIONS:
            sm = t2["families"][fam][cond]["summary"]
            bu = sm["by_utt_type"]
            lines.append(
                f"| {SYSTEM_LABELS[fam]} | {cond} | "
                f"{_num_msd(sm['total_flips']['mean'], sm['total_flips']['sd'])} | "
                f"{_num_msd(sm['bonafide_to_spoof']['mean'], sm['bonafide_to_spoof']['sd'])} | "
                f"{_num_msd(sm['spoof_to_bonafide']['mean'], sm['spoof_to_bonafide']['sd'])} | "
                f"{_num_msd(bu['voice_conversion']['spoof_to_bonafide']['mean'], bu['voice_conversion']['spoof_to_bonafide']['sd'])} | "
                f"{_num_msd(bu['adversarial_attack']['spoof_to_bonafide']['mean'], bu['adversarial_attack']['spoof_to_bonafide']['sd'])} | "
                f"{_num_msd(bu['replay']['total_flips']['mean'], bu['replay']['total_flips']['sd'])} |"
            )

    lines.extend(
        [
            "",
            "## D1. Phân bố đặc trưng audio trên dev-full (38.777 mẫu / 186 shard)",
            "",
            f"- **Cache:** `{d1['extraction']['cache_csv']}` (dùng lại cache: `{'có' if d1['extraction']['cache_reused'] else 'không'}`; thời gian bước D1: `{d1['extraction']['elapsed_seconds']:.2f}s`).",
            "- **Định nghĩa:** tính trên waveform gốc sau `peak`, trước crop 4 giây (`edge_silence_s` dùng khung 400 mẫu bước 160, lặng khi dB < max − 40 dB theo `trim_edges`).",
            "",
            "| utt_type | Số mẫu | duration_s (trung vị [IQR]) | edge_silence_s (trung vị [IQR], >0) | noise_floor_db (trung vị [IQR]) | silence_ratio (trung vị [IQR]) |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for utt in UTT_TYPES:
        row = d1["by_utt_type"][utt]
        f = row["features"]
        utt_label = f"{utt} (mô tả)" if utt == "replay" else utt
        nz = f["edge_silence_s"]["nonzero_count"]
        lines.append(
            f"| {utt_label} | {row['count']:,} | "
            f"{f['duration_s']['median']:.3f} [{f['duration_s']['iqr']:.3f}] | "
            f"{f['edge_silence_s']['median']:.3f} [{f['edge_silence_s']['iqr']:.3f}] ({nz}/{row['count']}) | "
            f"{f['noise_floor_db']['median']:.2f} [{f['noise_floor_db']['iqr']:.2f}] | "
            f"{f['silence_ratio']['median']:.4f} [{f['silence_ratio']['iqr']:.4f}] |".replace(",", ".")
        )

    lines.extend(
        [
            "",
            "## D2. Tỷ lệ lỗi trên dev-full theo tứ phân vị đặc trưng (TB ± SD qua 3 seed)",
            "",
            f"> {d2['binning_rule']} Khi có nhiều giá trị trùng tại 0 (ví dụ `edge_silence_s=0` chiếm >75% bonafide), các khoảng rỗng ghi `—`.",
            "",
        ]
    )
    for cls_name, cls_title in (("bonafide", "Lớp bonafide (FPR tại threshold dev)"), ("voice_conversion", "Lớp voice_conversion (tỷ lệ bỏ sót tại threshold dev)")):
        lines.extend(
            [
                f"### {cls_title}",
                "",
                "| Đặc trưng | Nhóm | Khoảng giá trị (số mẫu) | B0-v2 ×1 | X1 ×1 | X1 ×2 |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for feat in DEV_FEATURES:
            ref_summary = d2["families"]["X1"][cls_name][feat]["summary"]
            for idx in range(4):
                b0_bin = d2["families"]["B0-v2"][cls_name][feat]["summary"][idx]
                x1_bin = ref_summary[idx]
                x1s_bin = d2["families"]["X1-scale2"][cls_name][feat]["summary"][idx]
                if x1_bin["count"] > 0 and x1_bin["value_min"] is not None:
                    rng_str = f"[{x1_bin['value_min']:.4g}; {x1_bin['value_max']:.4g}] (n={x1_bin['count']})"
                else:
                    rng_str = f"rỗng (n=0)"
                lines.append(
                    f"| `{feat}` | {x1_bin['quartile']} {x1_bin['rule']} | {rng_str} | "
                    f"{_pct_msd(b0_bin['error_rate_mean'], b0_bin['error_rate_sd'])} | "
                    f"{_pct_msd(x1_bin['error_rate_mean'], x1_bin['error_rate_sd'])} | "
                    f"{_pct_msd(x1s_bin['error_rate_mean'], x1s_bin['error_rate_sd'])} |"
                )
        lines.append("")

    lines.extend(["## Giới hạn", ""])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def run_error_analysis(
    *,
    scoring_root: Path = DEFAULT_SCORING_ROOT,
    registry_paths: Sequence[Path] = DEFAULT_REGISTRIES,
    test_results_path: Path = DEFAULT_TEST_RESULTS,
    dev_manifest_path: Path = DEFAULT_DEV_MANIFEST,
    dev_artifact_dir: Path = DEFAULT_DEV_ARTIFACT,
    audio_config_path: Path = DEFAULT_AUDIO_CONFIG,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    output_md: Path = DEFAULT_OUTPUT_MD,
) -> dict[str, Any]:
    """Chạy toàn bộ quy trình ERR-01 và xuất báo cáo JSON/Markdown."""
    started = time.perf_counter()
    opened_paths: list[str] = []

    for p in (scoring_root, *registry_paths, test_results_path, dev_manifest_path, dev_artifact_dir, audio_config_path, cache_dir, output_json, output_md):
        reject_test_path(p)

    registry_by_id, registry_meta = load_registries(registry_paths, opened_paths)
    runs_by_key, sample_meta, test_inputs_meta = load_and_validate_test_scores(
        scoring_root,
        registry_by_id,
        expected_samples=EXPECTED_TEST_SAMPLES,
        expected_runs=EXPECTED_TEST_RUNS,
        opened_paths=opened_paths,
    )
    crosscheck = verify_against_test_results(
        runs_by_key,
        test_results_path,
        sample_meta["labels"],
        sample_meta["utt_types"],
        tol=FPR_FNR_TOL,
        opened_paths=opened_paths,
    )

    t1_out = compute_t1_analysis(runs_by_key, sample_meta)
    t2_out = compute_t2_analysis(runs_by_key, sample_meta)

    dev_manifest_rows, _ = read_dev_manifest(dev_manifest_path, DEV_MANIFEST_SHA256)
    feature_rows, d1_meta = load_or_extract_dev_features(
        dev_manifest_path,
        dev_artifact_dir,
        audio_config_path,
        cache_dir,
        opened_paths,
    )
    d1_by_utt = summarize_features_by_utt_type(feature_rows)
    dev_runs, dev_inputs_meta = load_dev_scores_from_registry(
        registry_by_id,
        D2_FAMILIES,
        dev_manifest_rows,
        opened_paths,
    )
    d2_out = compute_d2_analysis(feature_rows, dev_runs)

    # Bảo đảm không có đường dẫn nào chứa closed_test trong danh sách đã mở
    unique_opened = sorted(set(opened_paths))
    for p_str in unique_opened:
        require("closed_test" not in p_str.lower(), f"Phát hiện đường dẫn mở bị cấm: {p_str}")

    test_utt_counts = {utt: int(sample_meta["utt_types"].count(utt)) for utt in UTT_TYPES}
    dev_utt_counts = {utt: sum(1 for r in feature_rows if r["utt_type"] == utt) for utt in UTT_TYPES}

    report: dict[str, Any] = {
        "schema_version": 1,
        "task": "ERR-01",
        "analysis_type": "post_hoc_descriptive",
        "created_utc": utc_now(),
        "data_scope": {
            "snapshot": "VSASV-HF-public-snapshot-v1",
            "test": {
                "samples": EXPECTED_TEST_SAMPLES,
                "shards": EXPECTED_TEST_SHARDS,
                "speakers": len(set(sample_meta["speakers"])),
                "utt_type_counts": test_utt_counts,
                "source_note": "chỉ từ 36 file score trong reports/test_scoring/; không mở audio/manifest test",
            },
            "dev": {
                "samples": EXPECTED_DEV_SAMPLES,
                "shards": EXPECTED_DEV_SHARDS,
                "speakers": len({r["speaker_id"] for r in feature_rows}),
                "utt_type_counts": dev_utt_counts,
            },
        },
        "inputs": {
            "registries": registry_meta,
            "test_scoring_files": test_inputs_meta,
            "test_results_reference": {
                "path": crosscheck["reference_report"],
                "sha256": crosscheck["reference_report_sha256"],
            },
            "dev_feature_inputs": d1_meta["inputs"],
            "dev_source_reports": dev_inputs_meta,
        },
        "validation": {
            "step1_score_files_checked": len(test_inputs_meta),
            "step1_all_complete": True,
            "step1_samples_per_file": EXPECTED_TEST_SAMPLES,
            "step1_files_sha256": sample_meta["files_sha256"],
            "fpr_fnr_crosscheck": crosscheck,
            "opened_data_paths": unique_opened,
        },
        "T1": t1_out,
        "T2": t2_out,
        "D1": {
            "extraction": d1_meta,
            "by_utt_type": d1_by_utt,
        },
        "D2": d2_out,
        "limitations": [
            "Đây là phân tích hậu nghiệm sau khi đã thấy kết quả test (D032); không dùng để chọn mô hình hay đổi threshold.",
            "Đặc trưng audio chỉ tính trên tập dev (closed_dev_full_v1, 38.777 mẫu / 186 shard); tập test (closed_test_full_v1, 30.698 mẫu / 162 shard) chỉ dùng score đã lưu.",
            "Nhóm replay (~120 mẫu trên dev và test) chỉ mang tính mô tả (D032 mục 5), không dùng để rút kết luận.",
            "Tương quan giữa đặc trưng audio (độ dài, khoảng lặng, nền nhiễu) và tỷ lệ lỗi không chứng minh quan hệ nhân quả (D031).",
            "Kết quả chỉ áp dụng cho snapshot VSASV-HF-public-snapshot-v1 trong giao thức closed_train/dev/test speaker-disjoint; không tuyên bố tái lập official VSASV.",
        ],
        "wall_seconds": float(time.perf_counter() - started),
    }

    atomic_json(output_json, report)
    atomic_text(output_md, render_markdown(report))
    print(f"[ERR-01] Đã ghi {relpath(output_json)} và {relpath(output_md)} ({report['wall_seconds']:.2f}s).", flush=True)
    print(f"[ERR-01] Đường dẫn dữ liệu đã mở ({len(unique_opened)}): {', '.join(unique_opened[:5])} ...", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-root", type=Path, default=DEFAULT_SCORING_ROOT)
    parser.add_argument("--registries", nargs="+", type=Path, default=list(DEFAULT_REGISTRIES))
    parser.add_argument("--test-results", type=Path, default=DEFAULT_TEST_RESULTS)
    parser.add_argument("--dev-manifest", type=Path, default=DEFAULT_DEV_MANIFEST)
    parser.add_argument("--dev-artifact", type=Path, default=DEFAULT_DEV_ARTIFACT)
    parser.add_argument("--audio-config", type=Path, default=DEFAULT_AUDIO_CONFIG)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser


def main() -> int:
    ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        report = run_error_analysis(
            scoring_root=args.scoring_root,
            registry_paths=args.registries,
            test_results_path=args.test_results,
            dev_manifest_path=args.dev_manifest,
            dev_artifact_dir=args.dev_artifact,
            audio_config_path=args.audio_config,
            cache_dir=args.cache_dir,
            output_json=args.output_json,
            output_md=args.output_md,
        )
        print(
            json.dumps(
                {
                    "status": "complete",
                    "hard_samples": report["T1"]["t1e_hard_samples"]["count"],
                    "d1_seconds": report["D1"]["extraction"]["elapsed_seconds"],
                    "wall_seconds": report["wall_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        print("LỖI ERR-01: " + str(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
