"""OOD-01A: Kiểm tra metadata và chấm phép thử định tính ngoài phân bố (D039)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any, Callable, Sequence
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch

from app.inference import (
    DEFAULT_AUDIO_CONFIG_PATH,
    DEFAULT_REGISTRY_PATHS,
    DEFAULT_WEIGHTS_DIR,
    SUPPORTED_EXTENSIONS,
    DemoAudioConfig,
    DemoModelInfo,
    decode_audio,
    load_demo_audio_config,
    load_xlsr_from_info,
    predict_file,
    reject_closed_test_path,
    resample_to_target,
    select_demo_model,
    sha256_file,
    to_mono,
)
from scripts.analyze_errors import compute_audio_features_for_waveform
from scripts.probe_shortcut_sc02 import build_x1a_entry

DEFAULT_DATA_DIR = ROOT / "data/raw/ood_probe_v1"
DEFAULT_REPORT_JSON = ROOT / "reports/ood_probe_v1.json"
DEFAULT_REPORT_MD = ROOT / "reports/ood_probe_v1.md"

X1A_LATEST_PATH = (
    ROOT / "kaggle_outputs/x1a-d038-s1/checkpoints/xlsr_X1-L8-lr3e-5-aug_seed2026/LATEST.json"
)
X1A_REPORT_PATH = (
    ROOT / "kaggle_outputs/x1a-d038-s1/reports/xlsr_X1-L8-lr3e-5-aug_seed2026.json"
)
REGISTRY_MODEL_IDS: tuple[str, ...] = (
    "scale2-X1-L8-lr3e-5-seed2027",
    "X1-L8-lr3e-5-seed2026",
)
X1A_MODEL_ID = "X1-L8-lr3e-5-aug-seed2026"

METADATA_COLUMNS: tuple[str, ...] = (
    "file",
    "group",
    "expected",
    "speaker",
    "device",
    "condition",
    "engine",
    "voice",
    "sentence_id",
    "note",
)
VALID_GROUPS: tuple[str, ...] = ("A", "B", "C", "D")
GROUP_EXPECTED: dict[str, str] = {
    "A": "bonafide",
    "B": "spoof",
    "C": "spoof",
    "D": "bonafide",
}
AUDIO_SCAN_EXTENSIONS: frozenset[str] = SUPPORTED_EXTENSIONS | frozenset(
    {".m4a", ".aac", ".opus", ".wma", ".aif", ".aiff", ".mp4", ".webm"}
)
SPEAKER_PATTERN = re.compile(r"^S[1-9]\d*$")
WILSON_Z_95 = statistics.NormalDist().inv_cdf(0.975)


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


def utc_now() -> str:
    """Trả về dấu thời gian UTC theo chuẩn ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def _relpath_display(path: Path, root_dir: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _current_git_commit(root_dir: Path = ROOT) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    commit = res.stdout.strip()
    return commit or None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def wilson_ci_95(
    successes: int,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Tính khoảng tin cậy Wilson 95% cho tỷ lệ successes/total."""
    if total <= 0:
        raise ValueError("Tổng số mẫu để tính CI Wilson phải lớn hơn 0.")
    if successes < 0 or successes > total:
        raise ValueError(
            f"Số mẫu đạt ({successes}) phải nằm trong [0, {total}]."
        )
    p_hat = float(successes) / float(total)
    n_f = float(total)
    z2 = z * z
    denom = 1.0 + z2 / n_f
    center = (p_hat + z2 / (2.0 * n_f)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n_f + z2 / (4.0 * n_f * n_f))) / denom
    lower = 0.0 if successes == 0 else max(0.0, center - margin)
    upper = 1.0 if successes == total else min(1.0, center + margin)
    return float(lower), float(upper)


def validate_ood_dataset(
    data_dir: Path,
    metadata_path: Path,
) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    """Kiểm tra toàn vẹn thư mục dữ liệu OOD và tệp metadata.csv theo D039."""
    reject_closed_test_path(data_dir)
    reject_closed_test_path(metadata_path)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu OOD: {data_dir}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp metadata.csv: {metadata_path}")

    metadata_sha = sha256_file(metadata_path)
    data_root = data_dir.resolve()

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("Tệp metadata.csv rỗng hoặc thiếu dòng tiêu đề cột.")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"Tiêu đề metadata.csv có cột bị trùng: {fieldnames}")
        missing_cols = [c for c in METADATA_COLUMNS if c not in fieldnames]
        extra_cols = [c for c in fieldnames if c not in METADATA_COLUMNS]
        if missing_cols or extra_cols or tuple(fieldnames) != METADATA_COLUMNS:
            parts: list[str] = []
            if missing_cols:
                parts.append(f"thiếu cột {missing_cols}")
            if extra_cols:
                parts.append(f"dư cột {extra_cols}")
            if not missing_cols and not extra_cols:
                parts.append(f"sai thứ tự cột (cần {list(METADATA_COLUMNS)}, thực tế {list(fieldnames)})")
            raise ValueError("Schema metadata.csv không hợp lệ: " + "; ".join(parts) + ".")

        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(
            "Tệp metadata.csv không có dòng dữ liệu nào (chỉ có dòng tiêu đề)."
        )

    seen_paths: set[Path] = set()
    group_counts: dict[str, int] = {g: 0 for g in VALID_GROUPS}
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        line_no = idx + 2
        if None in row or any(v is None for v in row.values()):
            raise ValueError(
                f"Dòng {line_no} trong metadata.csv thiếu hoặc dư số cột so với tiêu đề."
            )

        file_raw = str(row["file"]).strip()
        if not file_raw:
            raise ValueError(f"Dòng {line_no} trong metadata.csv có cột 'file' bị trống.")
        reject_closed_test_path(file_raw)

        rel_candidate = Path(file_raw)
        if rel_candidate.is_absolute():
            raise ValueError(
                f"Dòng {line_no}: cột 'file' phải là đường dẫn tương đối trong data-dir, nhận '{file_raw}'."
            )
        resolved_file = (data_root / rel_candidate).resolve()
        reject_closed_test_path(resolved_file)
        if not resolved_file.is_relative_to(data_root):
            raise ValueError(
                f"Dòng {line_no}: đường dẫn '{file_raw}' vượt ra ngoài thư mục dữ liệu {data_dir}."
            )
        if resolved_file in seen_paths:
            raise ValueError(
                f"Dòng {line_no}: tệp âm thanh bị trùng lặp trong metadata.csv: '{file_raw}'."
            )
        if not resolved_file.is_file():
            raise FileNotFoundError(
                f"Dòng {line_no}: không tìm thấy tệp âm thanh '{file_raw}' tại {resolved_file}."
            )
        suffix = resolved_file.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            supported_str = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Dòng {line_no}: đuôi tệp '{suffix or '(không có đuôi)'}' của '{file_raw}' "
                f"không được hỗ trợ (chỉ hỗ trợ: {supported_str})."
            )

        group = str(row["group"]).strip()
        if group not in GROUP_EXPECTED:
            raise ValueError(
                f"Dòng {line_no}: cột 'group' không hợp lệ ('{group}'); "
                f"chỉ chấp nhận {list(VALID_GROUPS)}."
            )

        expected = str(row["expected"]).strip()
        if expected not in {"bonafide", "spoof"}:
            raise ValueError(
                f"Dòng {line_no}: cột 'expected' không hợp lệ ('{expected}'); "
                "chỉ chấp nhận 'bonafide' hoặc 'spoof'."
            )
        required_expected = GROUP_EXPECTED[group]
        if expected != required_expected:
            raise ValueError(
                f"Dòng {line_no}: mâu thuẫn giữa group='{group}' và expected='{expected}' "
                f"(nhóm {group} phải có expected='{required_expected}')."
            )

        speaker = str(row["speaker"]).strip()
        if not SPEAKER_PATTERN.fullmatch(speaker):
            raise ValueError(
                f"Dòng {line_no}: cột 'speaker' không hợp lệ ('{speaker}'); "
                "phải có dạng S1, S2, ... (không ghi tên thật)."
            )

        sid_raw = str(row["sentence_id"]).strip()
        if not sid_raw.isdigit():
            raise ValueError(
                f"Dòng {line_no}: cột 'sentence_id' phải là số nguyên từ 1 đến 10, nhận '{sid_raw}'."
            )
        sentence_id = int(sid_raw)
        if sentence_id < 1 or sentence_id > 10:
            raise ValueError(
                f"Dòng {line_no}: cột 'sentence_id'={sentence_id} nằm ngoài khoảng 1..10."
            )

        seen_paths.add(resolved_file)
        group_counts[group] += 1
        rel_posix = resolved_file.relative_to(data_root).as_posix()

        records.append(
            {
                "file": rel_posix,
                "full_path": resolved_file,
                "sha256": sha256_file(resolved_file),
                "group": group,
                "expected": expected,
                "speaker": speaker,
                "device": str(row["device"]).strip(),
                "condition": str(row["condition"]).strip(),
                "engine": str(row["engine"]).strip(),
                "voice": str(row["voice"]).strip(),
                "sentence_id": sentence_id,
                "note": str(row["note"]).strip(),
            }
        )

    extra_audio_files: list[str] = []
    for candidate in sorted(data_root.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() not in AUDIO_SCAN_EXTENSIONS:
            continue
        resolved_cand = candidate.resolve()
        if resolved_cand not in seen_paths:
            extra_audio_files.append(resolved_cand.relative_to(data_root).as_posix())

    if extra_audio_files:
        preview = ", ".join(extra_audio_files[:10])
        suffix_msg = (
            f" (và {len(extra_audio_files) - 10} tệp khác)"
            if len(extra_audio_files) > 10
            else ""
        )
        raise ValueError(
            f"Phát hiện {len(extra_audio_files)} tệp âm thanh thừa trong {data_dir} "
            f"nhưng không có trong metadata.csv: {preview}{suffix_msg}."
        )

    return records, metadata_sha, group_counts


def build_x1a_model_info(
    *,
    latest_path: Path = X1A_LATEST_PATH,
    report_path: Path = X1A_REPORT_PATH,
    root_dir: Path = ROOT,
) -> tuple[DemoModelInfo, dict[str, Any]]:
    """Dựng DemoModelInfo cho X1A từ LATEST.json và report X1A-02 (không qua registry)."""
    reject_closed_test_path(latest_path)
    reject_closed_test_path(report_path)
    entry = build_x1a_entry(latest_path, report_path)
    ckpt_raw = Path(str(entry["checkpoint"]))
    ckpt_path = ckpt_raw.resolve() if ckpt_raw.is_absolute() else (root_dir / ckpt_raw).resolve()
    reject_closed_test_path(ckpt_path)

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != str(entry["checkpoint_sha256"]):
        raise ValueError(
            f"SHA-256 checkpoint của X1A không khớp output X1A-02: "
            f"thực tế={actual_sha}, kỳ vọng={entry['checkpoint_sha256']}"
        )

    info = DemoModelInfo(
        model_id=str(entry["model_id"]),
        family=str(entry["family"]),
        dev_eer=float(entry["dev_eer"]),
        decision_threshold=float(entry["decision_threshold"]),
        checkpoint_relpath=str(entry["checkpoint"]),
        checkpoint_path=ckpt_path,
        checkpoint_sha256=str(entry["checkpoint_sha256"]),
        source_report=str(entry["source_report"]),
        registry_path=report_path,
        training_seed=2026,
    )
    return info, entry


def build_ood_model_specs(
    *,
    registry_paths: Sequence[str | Path] = DEFAULT_REGISTRY_PATHS,
    x1a_latest_path: Path = X1A_LATEST_PATH,
    x1a_report_path: Path = X1A_REPORT_PATH,
    root_dir: Path = ROOT,
) -> list[dict[str, Any]]:
    """Tạo danh sách 3 mô hình theo D039 mục 2 với threshold từ nguồn của từng mô hình."""
    specs: list[dict[str, Any]] = []
    for model_id in REGISTRY_MODEL_IDS:
        info = select_demo_model(
            registry_paths,
            model_id=model_id,
            root_dir=root_dir,
        )
        specs.append(
            {
                "info": info,
                "threshold_source": "development_eer (registry)",
                "threshold_source_path": _relpath_display(info.registry_path, root_dir),
            }
        )

    x1a_info, _ = build_x1a_model_info(
        latest_path=x1a_latest_path,
        report_path=x1a_report_path,
        root_dir=root_dir,
    )
    specs.append(
        {
            "info": x1a_info,
            "threshold_source": "development_eer",
            "threshold_source_path": _relpath_display(x1a_report_path, root_dir),
        }
    )
    return specs


def extract_ood_audio_features(
    records: Sequence[dict[str, Any]],
    audio_cfg: DemoAudioConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Giải mã, chuyển mono, resample 16 kHz như demo rồi tính đặc trưng ERR-01 cho từng tệp."""
    valid_items: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for rec in records:
        full_path = Path(rec["full_path"])
        try:
            raw_wave, native_sr = decode_audio(full_path)
            mono = to_mono(raw_wave)
            resampled = resample_to_target(
                mono,
                native_sr,
                audio_cfg.target_sample_rate,
            )
            features = compute_audio_features_for_waveform(
                resampled.numpy(),
                sample_rate=audio_cfg.target_sample_rate,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            excluded.append(
                {
                    "file": rec["file"],
                    "sha256": rec["sha256"],
                    "group": rec["group"],
                    "expected": rec["expected"],
                    "speaker": rec["speaker"],
                    "device": rec["device"],
                    "condition": rec["condition"],
                    "engine": rec["engine"],
                    "voice": rec["voice"],
                    "sentence_id": rec["sentence_id"],
                    "note": rec["note"],
                    "reason": str(exc),
                }
            )
            continue

        item = dict(rec)
        item["audio_features"] = {
            "sample_rate_native": int(native_sr),
            "duration_s": float(features["duration_s"]),
            "edge_silence_s": float(features["edge_silence_s"]),
            "noise_floor_db": float(features["noise_floor_db"]),
            "silence_ratio": float(features["silence_ratio"]),
        }
        item["models"] = {}
        valid_items.append(item)

    return valid_items, excluded


def _value_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "n": len(values),
        "min": float(min(values)),
        "median": float(statistics.median(values)),
        "mean": float(statistics.mean(values)),
        "max": float(max(values)),
    }


def summarize_slice(
    items: Sequence[dict[str, Any]],
    model_id: str,
) -> dict[str, Any]:
    """Tổng hợp số đúng, tỷ lệ đúng, Wilson CI 95%, FPR/miss, score và đặc trưng."""
    n = len(items)
    if n == 0:
        raise ValueError(f"Không có mẫu nào để tổng hợp cho mô hình {model_id}.")

    correct_items: list[dict[str, Any]] = []
    incorrect_items: list[dict[str, Any]] = []
    scores: list[float] = []
    bonafide_items: list[dict[str, Any]] = []
    spoof_items: list[dict[str, Any]] = []

    for item in items:
        mres = item["models"][model_id]
        scores.append(float(mres["file_score"]))
        if mres["correct"]:
            correct_items.append(item)
        else:
            incorrect_items.append(item)
        if item["expected"] == "bonafide":
            bonafide_items.append(item)
        else:
            spoof_items.append(item)

    n_correct = len(correct_items)
    acc = float(n_correct) / float(n)
    acc_ci = list(wilson_ci_95(n_correct, n))

    n_bonafide = len(bonafide_items)
    if n_bonafide > 0:
        false_positives = sum(
            1 for item in bonafide_items if not item["models"][model_id]["correct"]
        )
        fpr: float | None = float(false_positives) / float(n_bonafide)
        fpr_ci: list[float] | None = list(wilson_ci_95(false_positives, n_bonafide))
    else:
        false_positives = None
        fpr = None
        fpr_ci = None

    n_spoof = len(spoof_items)
    if n_spoof > 0:
        misses = sum(
            1 for item in spoof_items if not item["models"][model_id]["correct"]
        )
        miss_rate: float | None = float(misses) / float(n_spoof)
        miss_ci: list[float] | None = list(wilson_ci_95(misses, n_spoof))
    else:
        misses = None
        miss_rate = None
        miss_ci = None

    return {
        "n": n,
        "n_correct": n_correct,
        "n_incorrect": len(incorrect_items),
        "accuracy": acc,
        "accuracy_ci_95": acc_ci,
        "n_bonafide": n_bonafide,
        "false_positives": false_positives,
        "fpr": fpr,
        "fpr_ci_95": fpr_ci,
        "n_spoof": n_spoof,
        "misses": misses,
        "miss_rate": miss_rate,
        "miss_rate_ci_95": miss_ci,
        "score_distribution": {
            "min": float(min(scores)),
            "median": float(statistics.median(scores)),
            "max": float(max(scores)),
        },
        "feature_comparison": {
            "edge_silence_s": {
                "correct": _value_stats(
                    [float(it["audio_features"]["edge_silence_s"]) for it in correct_items]
                ),
                "incorrect": _value_stats(
                    [float(it["audio_features"]["edge_silence_s"]) for it in incorrect_items]
                ),
            },
            "noise_floor_db": {
                "correct": _value_stats(
                    [float(it["audio_features"]["noise_floor_db"]) for it in correct_items]
                ),
                "incorrect": _value_stats(
                    [float(it["audio_features"]["noise_floor_db"]) for it in incorrect_items]
                ),
            },
        },
    }


def _group_by_key(
    items: Sequence[dict[str, Any]],
    field: str,
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        raw_val = str(item.get(field, "")).strip()
        key = raw_val if raw_val else "(không ghi)"
        buckets.setdefault(key, []).append(item)
    return dict(sorted(buckets.items(), key=lambda kv: kv[0]))


def build_summary(
    per_file: Sequence[dict[str, Any]],
    model_specs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Dựng bảng tổng hợp theo mô hình × {overall, group, engine, device, condition}."""
    summary: dict[str, Any] = {}
    for spec in model_specs:
        model_id = spec["info"].model_id
        if not per_file:
            summary[model_id] = {
                "overall": None,
                "by_group": {},
                "by_engine": {},
                "by_device": {},
                "by_condition": {},
            }
            continue
        summary[model_id] = {
            "overall": summarize_slice(per_file, model_id),
            "by_group": {
                k: summarize_slice(v, model_id)
                for k, v in _group_by_key(per_file, "group").items()
            },
            "by_engine": {
                k: summarize_slice(v, model_id)
                for k, v in _group_by_key(per_file, "engine").items()
            },
            "by_device": {
                k: summarize_slice(v, model_id)
                for k, v in _group_by_key(per_file, "device").items()
            },
            "by_condition": {
                k: summarize_slice(v, model_id)
                for k, v in _group_by_key(per_file, "condition").items()
            },
        }
    return summary


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100.0:.2f}%"


def _fmt_ci(ci: Sequence[float] | None) -> str:
    if not ci:
        return "—"
    return f"[{ci[0] * 100.0:.2f}%, {ci[1] * 100.0:.2f}%]"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Sinh báo cáo Markdown theo D039 mục 4–5 và phần Giới hạn."""
    ident = payload["identity"]
    lines: list[str] = [
        "# Báo cáo phép thử định tính ngoài phân bố (OOD-01, D039)",
        "",
        "## 1. Nhận dạng phép thử và dữ liệu",
        "",
        f"- Thời gian tạo (UTC): `{ident['generated_at_utc']}`",
        f"- Commit nền: `{ident['git_commit'] or 'không xác định'}`",
        f"- Thư mục dữ liệu: `{ident['data_dir']}`",
        f"- Tệp metadata: `{ident['metadata_path']}` (SHA-256: `{ident['metadata_sha256']}`)",
        f"- Cấu hình âm thanh: `{ident['audio_config_path']}` (SHA-256: `{ident['audio_config_sha256']}`)",
        f"- Tổng số tệp trong metadata: **{ident['total_metadata_files']}** "
        f"(đã chấm: **{ident['scored_files']}**, loại do lỗi giải mã: **{ident['excluded_files']}**)",
        "",
        "### Mô hình và threshold (khóa từ dev-full của chính mô hình)",
        "",
        "| model_id | family | dev_eer | decision_threshold | threshold_source | checkpoint_sha256 |",
        "|---|---|---:|---:|---|---|",
    ]
    for m in ident["models"]:
        lines.append(
            f"| `{m['model_id']}` | {m['family']} | {_fmt_pct(m['dev_eer'])} | "
            f"`{m['decision_threshold']:.12g}` | {m['threshold_source']} | `{m['checkpoint_sha256']}` |"
        )

    excluded = payload["excluded"]
    lines.extend(["", "## 2. Tệp bị loại do không giải mã được", ""])
    if not excluded:
        lines.append("Không có tệp nào bị loại; toàn bộ tệp trong metadata đều được chấm.")
    else:
        lines.extend(
            [
                "| Tệp | Nhóm | Nhãn kỳ vọng | Lý do loại |",
                "|---|---|---|---|",
            ]
        )
        for ex in excluded:
            lines.append(
                f"| `{ex['file']}` | {ex['group']} | {ex['expected']} | {ex['reason']} |"
            )

    summary = payload["summary"]
    per_file = payload["per_file"]

    lines.extend(["", "## 3. Tổng hợp kết quả theo mô hình", ""])
    dim_labels = (
        ("by_group", "Theo nhóm (group)"),
        ("by_engine", "Theo công cụ (engine)"),
        ("by_device", "Theo thiết bị (device)"),
        ("by_condition", "Theo điều kiện (condition)"),
    )
    for m in ident["models"]:
        mid = m["model_id"]
        msum = summary.get(mid) or {}
        lines.extend([f"### Mô hình `{mid}`", ""])
        overall = msum.get("overall")
        if overall is None:
            lines.append("Không có tệp hợp lệ để tổng hợp.")
            lines.append("")
            continue

        lines.append(
            f"- Tổng quan: **{overall['n_correct']}/{overall['n']}** đúng "
            f"({_fmt_pct(overall['accuracy'])}, CI Wilson 95%: {_fmt_ci(overall['accuracy_ci_95'])}); "
            f"FPR bonafide: {_fmt_pct(overall['fpr'])} ({overall['false_positives']}/{overall['n_bonafide']}); "
            f"Miss spoof: {_fmt_pct(overall['miss_rate'])} ({overall['misses']}/{overall['n_spoof']})."
        )
        lines.append("")

        for dim_key, dim_title in dim_labels:
            lines.extend(
                [
                    f"#### {dim_title}",
                    "",
                    "| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |",
                    "|---|---:|---:|---:|---|---:|---:|---|",
                ]
            )
            for key, stats in (msum.get(dim_key) or {}).items():
                sd = stats["score_distribution"]
                fpr_str = (
                    f"{_fmt_pct(stats['fpr'])} ({stats['false_positives']}/{stats['n_bonafide']})"
                    if stats["fpr"] is not None
                    else "—"
                )
                miss_str = (
                    f"{_fmt_pct(stats['miss_rate'])} ({stats['misses']}/{stats['n_spoof']})"
                    if stats["miss_rate"] is not None
                    else "—"
                )
                score_str = f"{sd['min']:.4f} / {sd['median']:.4f} / {sd['max']:.4f}"
                lines.append(
                    f"| `{key}` | {stats['n']} | {stats['n_correct']} | "
                    f"{_fmt_pct(stats['accuracy'])} | {_fmt_ci(stats['accuracy_ci_95'])} | "
                    f"{fpr_str} | {miss_str} | {score_str} |"
                )
            lines.append("")

        fc = overall["feature_comparison"]
        lines.extend(
            [
                "#### So sánh đặc trưng âm thanh giữa tệp đúng và sai",
                "",
                "| Đặc trưng | Tập | n | Min | Trung vị | Trung bình | Max |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for feat_name, label_txt in (
            ("edge_silence_s", "edge_silence_s (giây)"),
            ("noise_floor_db", "noise_floor_db (dB)"),
        ):
            for outcome_key, outcome_label in (("correct", "Đúng"), ("incorrect", "Sai")):
                st = fc[feat_name][outcome_key]
                lines.append(
                    f"| {label_txt} | {outcome_label} | {st['n']} | "
                    f"{_fmt_num(st['min'])} | {_fmt_num(st['median'])} | "
                    f"{_fmt_num(st['mean'])} | {_fmt_num(st['max'])} |"
                )
        lines.append("")

        incorrect_rows = [
            it for it in per_file if not it["models"][mid]["correct"]
        ]
        lines.extend([f"#### Danh sách mọi tệp chấm sai ({len(incorrect_rows)} tệp)", ""])
        if not incorrect_rows:
            lines.append("Không có tệp nào bị chấm sai.")
        else:
            lines.extend(
                [
                    "| Tệp | Nhóm | Kỳ vọng | Dự đoán | Score | Threshold | Công cụ | Thiết bị | Điều kiện | edge_silence_s | noise_floor_db |",
                    "|---|---|---|---|---:|---:|---|---|---|---:|---:|",
                ]
            )
            for it in incorrect_rows:
                mres = it["models"][mid]
                af = it["audio_features"]
                lines.append(
                    f"| `{it['file']}` | {it['group']} | {it['expected']} | "
                    f"{mres['predicted_label']} ({mres['verdict']}) | "
                    f"{mres['file_score']:.6f} | {mres['threshold']:.6g} | "
                    f"{it['engine'] or '—'} | {it['device'] or '—'} | {it['condition'] or '—'} | "
                    f"{af['edge_silence_s']:.4f} | {af['noise_floor_db']:.2f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Diễn giải và giới hạn",
            "",
            "- **Diễn giải (D039 mục 5):** kết quả chỉ là minh họa định tính hậu nghiệm, "
            "**không phải EER**, **không thay kết quả chính** của D032, D035, D036, và "
            "**không dùng để chọn mô hình**. Không suy rộng thành tuyên bố phát hiện được TTS nói chung.",
            "- **Giới hạn (D039):** mẫu nhỏ, ít người nói, không đại diện; "
            "công cụ TTS chọn theo khả năng tiếp cận; điều kiện thu không kiểm soát chặt.",
            "",
        ]
    )
    return "\n".join(lines)


def run_ood_probe(
    *,
    data_dir: Path,
    metadata_path: Path | None = None,
    report_json: Path = DEFAULT_REPORT_JSON,
    report_md: Path = DEFAULT_REPORT_MD,
    validate_only: bool = False,
    audio_config_path: Path = DEFAULT_AUDIO_CONFIG_PATH,
    registry_paths: Sequence[str | Path] = DEFAULT_REGISTRY_PATHS,
    x1a_latest_path: Path = X1A_LATEST_PATH,
    x1a_report_path: Path = X1A_REPORT_PATH,
    weights_dir: str | Path = DEFAULT_WEIGHTS_DIR,
    root_dir: Path = ROOT,
    model_specs_override: Sequence[dict[str, Any]] | None = None,
    model_loader: Callable[[DemoModelInfo], torch.nn.Module] | None = None,
    log_stream: Any = sys.stdout,
) -> dict[str, Any]:
    """Kiểm metadata và (nếu không --validate-only) chấm 3 mô hình trên dữ liệu OOD."""
    reject_closed_test_path(data_dir)
    resolved_metadata = (data_dir / "metadata.csv") if metadata_path is None else metadata_path
    reject_closed_test_path(resolved_metadata)
    reject_closed_test_path(report_json)
    reject_closed_test_path(report_md)

    records, metadata_sha, group_counts = validate_ood_dataset(data_dir, resolved_metadata)

    if validate_only:
        summary_msg = (
            f"[OOD-VALIDATE] Hợp lệ: {len(records)} tệp "
            f"(A={group_counts['A']}, B={group_counts['B']}, "
            f"C={group_counts['C']}, D={group_counts['D']}) | "
            f"metadata_sha256={metadata_sha}"
        )
        if log_stream is not None:
            print(summary_msg, file=log_stream)
        return {
            "validate_only": True,
            "total_files": len(records),
            "group_counts": group_counts,
            "metadata_sha256": metadata_sha,
        }

    audio_cfg = load_demo_audio_config(audio_config_path)
    audio_cfg_sha = sha256_file(audio_config_path)
    model_specs = (
        list(model_specs_override)
        if model_specs_override is not None
        else build_ood_model_specs(
            registry_paths=registry_paths,
            x1a_latest_path=x1a_latest_path,
            x1a_report_path=x1a_report_path,
            root_dir=root_dir,
        )
    )

    active_records, excluded = extract_ood_audio_features(records, audio_cfg)

    def _default_loader(info: DemoModelInfo) -> torch.nn.Module:
        return load_xlsr_from_info(
            info,
            weights_dir=weights_dir,
            root_dir=root_dir,
            log_stream=None,
        )

    loader_fn = _default_loader if model_loader is None else model_loader

    for spec in model_specs:
        info: DemoModelInfo = spec["info"]
        if log_stream is not None:
            print(
                f"[OOD] Đang nạp mô hình {info.model_id} (threshold={info.decision_threshold:.12g})...",
                file=log_stream,
            )
        model = loader_fn(info)
        try:
            kept_records: list[dict[str, Any]] = []
            for item in active_records:
                try:
                    res = predict_file(
                        item["full_path"],
                        model,
                        info,
                        audio_config=audio_cfg,
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    excluded.append(
                        {
                            "file": item["file"],
                            "sha256": item["sha256"],
                            "group": item["group"],
                            "expected": item["expected"],
                            "speaker": item["speaker"],
                            "device": item["device"],
                            "condition": item["condition"],
                            "engine": item["engine"],
                            "voice": item["voice"],
                            "sentence_id": item["sentence_id"],
                            "note": item["note"],
                            "reason": str(exc),
                        }
                    )
                    continue

                predicted_label = "spoof" if res["verdict"] == "Giả mạo" else "bonafide"
                item["models"][info.model_id] = {
                    "file_score": float(res["file_score"]),
                    "verdict": str(res["verdict"]),
                    "predicted_label": predicted_label,
                    "correct": bool(predicted_label == item["expected"]),
                    "threshold": float(res["threshold"]),
                    "n_windows": int(res["n_windows"]),
                    "max_window": dict(res["max_window"]),
                    "warnings": list(res["warnings"]),
                }
                kept_records.append(item)
            active_records = kept_records
        finally:
            del model
            gc.collect()

    per_file: list[dict[str, Any]] = []
    for item in active_records:
        per_file.append(
            {
                "file": item["file"],
                "sha256": item["sha256"],
                "group": item["group"],
                "expected": item["expected"],
                "speaker": item["speaker"],
                "device": item["device"],
                "condition": item["condition"],
                "engine": item["engine"],
                "voice": item["voice"],
                "sentence_id": item["sentence_id"],
                "note": item["note"],
                "audio_features": item["audio_features"],
                "models": item["models"],
            }
        )

    summary = build_summary(per_file, model_specs)
    payload: dict[str, Any] = {
        "decision": "D039",
        "identity": {
            "generated_at_utc": utc_now(),
            "git_commit": _current_git_commit(root_dir),
            "data_dir": _relpath_display(data_dir, root_dir),
            "metadata_path": _relpath_display(resolved_metadata, root_dir),
            "metadata_sha256": metadata_sha,
            "audio_config_path": _relpath_display(audio_config_path, root_dir),
            "audio_config_sha256": audio_cfg_sha,
            "total_metadata_files": len(records),
            "scored_files": len(per_file),
            "excluded_files": len(excluded),
            "audio_files_sha256": {rec["file"]: rec["sha256"] for rec in records},
            "models": [
                {
                    "model_id": spec["info"].model_id,
                    "family": spec["info"].family,
                    "dev_eer": float(spec["info"].dev_eer),
                    "decision_threshold": float(spec["info"].decision_threshold),
                    "threshold_source": spec["threshold_source"],
                    "threshold_source_path": spec["threshold_source_path"],
                    "checkpoint_relpath": spec["info"].checkpoint_relpath,
                    "checkpoint_sha256": spec["info"].checkpoint_sha256,
                    "source_report": spec["info"].source_report,
                }
                for spec in model_specs
            ],
        },
        "excluded": excluded,
        "per_file": per_file,
        "summary": summary,
    }

    _atomic_write_json(report_json, payload)
    _atomic_write_text(report_md, render_markdown_report(payload))

    if log_stream is not None:
        print(
            f"[OOD] Hoàn tất chấm {len(per_file)}/{len(records)} tệp "
            f"(loại {len(excluded)} tệp lỗi giải mã). "
            f"Báo cáo: {report_json}, {report_md}",
            file=log_stream,
        )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra dữ liệu và chấm phép thử ngoài phân bố OOD-01 (D039)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Thư mục chứa tệp âm thanh và metadata.csv (mặc định: data/raw/ood_probe_v1).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Đường dẫn tới metadata.csv (mặc định: <data-dir>/metadata.csv).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_REPORT_JSON,
        help="Đường dẫn xuất báo cáo JSON (mặc định: reports/ood_probe_v1.json).",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=DEFAULT_REPORT_MD,
        help="Đường dẫn xuất báo cáo Markdown (mặc định: reports/ood_probe_v1.md).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Chỉ kiểm tra metadata và tệp âm thanh, in số lượng theo nhóm và không nạp mô hình.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ensure_utf8_stdio()
    args = parse_args(argv)
    try:
        run_ood_probe(
            data_dir=args.data_dir,
            metadata_path=args.metadata,
            report_json=args.report_json,
            report_md=args.report_md,
            validate_only=args.validate_only,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"[LỖI OOD-01] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
