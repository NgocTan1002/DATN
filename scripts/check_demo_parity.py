"""Kiểm tra tương đương suy luận demo (8 mẫu closed_dev <= 64.000 mẫu) theo tiêu chí D034."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from app.inference import (
    load_demo_audio_config,
    load_demo_model,
    predict_file,
    reject_closed_test_path,
)
from scripts import probe_shortcut_dev as shared
from scripts import probe_shortcut_x1_final_d034 as d034
from src.data.packed import PackedManifestDataset

DEV_ARTIFACT_DIR = ROOT / "data/processed/packed/closed_dev_full_v1"
REPORT_JSON = ROOT / "reports/demo_parity.json"
REPORT_MD = ROOT / "reports/demo_parity.md"
MAX_SAMPLES_PER_CLASS = 4
SHORT_MAX_SAMPLES = 64_000


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            encoding = (getattr(stream, "encoding", None) or "").lower().replace("_", "-")
            if encoding != "utf-8":
                reconfigure(encoding="utf-8")


def select_short_dev_records(
    dataset: PackedManifestDataset,
    *,
    per_class: int = MAX_SAMPLES_PER_CLASS,
    max_num_samples: int = SHORT_MAX_SAMPLES,
) -> list[tuple[int, Any]]:
    """Chọn theo thứ tự index các mẫu closed_dev đầu tiên có num_samples <= max_num_samples."""
    bonafide: list[tuple[int, Any]] = []
    spoof: list[tuple[int, Any]] = []
    for idx, rec in enumerate(dataset.records):
        if rec.split != "closed_dev":
            raise ValueError(f"Phát hiện mẫu không thuộc closed_dev: {rec.split}")
        if rec.num_samples > max_num_samples:
            continue
        if rec.binary_label == 0 and len(bonafide) < per_class:
            bonafide.append((idx, rec))
        elif rec.binary_label == 1 and len(spoof) < per_class:
            spoof.append((idx, rec))
        if len(bonafide) == per_class and len(spoof) == per_class:
            break

    if len(bonafide) < per_class or len(spoof) < per_class:
        raise RuntimeError(
            f"Không đủ {per_class} bonafide + {per_class} spoof có num_samples <= {max_num_samples} "
            f"(tìm được {len(bonafide)} bonafide, {len(spoof)} spoof)."
        )
    selected = bonafide + spoof
    selected.sort(key=lambda item: item[0])
    return selected


def run_parity_check(
    *,
    artifact_dir: Path = DEV_ARTIFACT_DIR,
    report_json: Path = REPORT_JSON,
    report_md: Path = REPORT_MD,
    model_id: str | None = None,
    keep_wav_dir: Path | None = None,
) -> dict[str, Any]:
    reject_closed_test_path(artifact_dir)
    reject_closed_test_path(report_json)
    reject_closed_test_path(report_md)
    if keep_wav_dir is not None:
        reject_closed_test_path(keep_wav_dir)

    audio_config = load_demo_audio_config()
    model, model_info = load_demo_model(model_id=model_id, log_stream=sys.stdout)

    source_report_path = (ROOT / model_info.source_report).resolve()
    reject_closed_test_path(source_report_path)
    if not source_report_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy source_report: {source_report_path}")

    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    saved_records = source_report["controller"]["best"]["development"]["records"]
    saved_by_file = {str(r["file"]): float(r["score"]) for r in saved_records}

    dataset = PackedManifestDataset(
        artifact_dir,
        training=False,
        target_samples=audio_config.segment_samples,
        amplitude_policy="none",
        allow_test=False,
    )
    if dataset.split != "closed_dev" or dataset.target_sample_rate != audio_config.target_sample_rate:
        raise ValueError("Artifact parity phải là closed_dev 16 kHz.")

    selected = select_short_dev_records(dataset)

    rows: list[dict[str, Any]] = []
    raw_logits: list[float] = []
    saved_scores: list[float] = []
    observed_scores: list[float] = []

    def _run_in_dir(wav_root: Path) -> None:
        wav_root.mkdir(parents=True, exist_ok=True)
        for order_idx, (artifact_idx, rec) in enumerate(selected):
            if rec.file not in saved_by_file:
                raise KeyError(f"Thiếu score tham chiếu trong source_report cho tệp: {rec.file}")
            raw_wave = np.asarray(
                dataset._waveforms[rec.offset_samples : rec.offset_samples + rec.num_samples],
                dtype="<f4",
            )
            safe_stem = rec.file.replace("/", "_").replace("\\", "_")
            wav_path = wav_root / f"{order_idx:02d}_{safe_stem}"
            if wav_path.suffix.lower() != ".wav":
                wav_path = wav_path.with_suffix(".wav")
            sf.write(str(wav_path), raw_wave, audio_config.target_sample_rate, subtype="FLOAT")

            pred = predict_file(
                wav_path,
                model,
                model_info,
                audio_config=audio_config,
            )
            if pred["n_windows"] != 1:
                raise RuntimeError(
                    f"Mẫu ngắn {rec.file} ({rec.num_samples} mẫu) phải có n_windows=1, "
                    f"nhận được {pred['n_windows']}."
                )

            demo_logit = float(pred["window_logits"][0])
            demo_score = float(pred["file_score"])
            saved_score = float(saved_by_file[rec.file])
            saved_f32 = np.float32(saved_score)
            saved_logit = float(shared.stable_logit([float(saved_f32)])[0])
            below = float(np.nextafter(saved_f32, np.float32(0), dtype=np.float32))
            above = float(np.nextafter(saved_f32, np.float32(1), dtype=np.float32))
            gap = float(
                max(
                    abs(float(shared.stable_logit([above])[0]) - saved_logit),
                    abs(saved_logit - float(shared.stable_logit([below])[0])),
                )
            )
            abs_logit_diff = abs(demo_logit - saved_logit)
            saved_verdict = "Giả mạo" if saved_score >= model_info.decision_threshold else "Thật"
            demo_verdict = str(pred["verdict"])

            raw_logits.append(demo_logit)
            saved_scores.append(saved_score)
            observed_scores.append(demo_score)
            rows.append(
                {
                    "artifact_index": int(artifact_idx),
                    "file": rec.file,
                    "binary_label": int(rec.binary_label),
                    "utt_type": rec.utt_type,
                    "num_samples": int(rec.num_samples),
                    "saved_score": saved_score,
                    "saved_logit": saved_logit,
                    "demo_score": demo_score,
                    "demo_logit": demo_logit,
                    "abs_logit_diff": abs_logit_diff,
                    "float32_gap_logit": gap,
                    "saved_verdict": saved_verdict,
                    "demo_verdict": demo_verdict,
                    "decision_flipped": saved_verdict != demo_verdict,
                    "temp_wav": str(wav_path) if keep_wav_dir is not None else None,
                }
            )

    if keep_wav_dir is not None:
        _run_in_dir(keep_wav_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="demo_parity_") as tmp_dir:
            _run_in_dir(Path(tmp_dir))

    parity = d034.check_logit_reproduction_d034(
        raw_logits,
        saved_scores,
        threshold=model_info.decision_threshold,
        observed_scores=observed_scores,
    )

    try:
        reg_rel = model_info.registry_path.relative_to(ROOT).as_posix()
    except ValueError:
        reg_rel = str(model_info.registry_path)

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split": "closed_dev",
        "artifact_dir": artifact_dir.relative_to(ROOT).as_posix(),
        "model_id": model_info.model_id,
        "family": model_info.family,
        "registry": reg_rel,
        "source_report": model_info.source_report,
        "checkpoint_sha256": model_info.checkpoint_sha256,
        "dev_eer": float(model_info.dev_eer),
        "threshold": float(model_info.decision_threshold),
        "n_samples": len(rows),
        "parity_d034": parity,
        "samples": rows,
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Kiểm tra tương đương suy luận demo (DEMO-01 Parity)",
        "",
        f"- **Thời điểm (UTC):** {payload['generated_utc']}",
        f"- **Split:** `{payload['split']}` (`{payload['artifact_dir']}`)",
        f"- **Model ID:** `{payload['model_id']}` (family `{payload['family']}`)",
        f"- **Registry:** `{payload['registry']}`",
        f"- **Source report:** `{payload['source_report']}`",
        f"- **Checkpoint SHA-256:** `{payload['checkpoint_sha256']}`",
        f"- **Dev EER:** `{payload['dev_eer']:.6f}` ({payload['dev_eer'] * 100:.4f}%)",
        f"- **Decision threshold (closed_dev):** `{payload['threshold']:.12g}`",
        f"- **Kết quả D034:** **{'ĐẠT' if parity['passed'] else 'KHÔNG ĐẠT'}** "
        f"({payload['n_samples']}/{payload['n_samples']} mẫu)",
        f"- **Max |Δlogit|:** `{parity['max_abs_logit_difference']:.6e}`",
        f"- **Max float32 gap logit:** `{parity['max_float32_gap_logit']:.6e}`",
        f"- **Max excess over tolerance:** `{parity['max_excess_over_tolerance']:.6e}`",
        f"- **Số đổi quyết định / ngoài biên 0,05:** "
        f"`{parity['decision_flips']}` / `{parity['flips_outside_0_05_margin']}`",
        "",
        "## Chi tiết 8 mẫu closed_dev (≤ 64.000 mẫu)",
        "",
        "| Index | File | Nhãn | Loại | Số mẫu | Score lưu | Logit lưu | Score demo | Logit demo | |Δlogit| | Gap f32 | Kết luận |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['artifact_index']} | `{row['file']}` | {row['binary_label']} | {row['utt_type']} "
            f"| {row['num_samples']} | {row['saved_score']:.6e} | {row['saved_logit']:.6f} "
            f"| {row['demo_score']:.6e} | {row['demo_logit']:.6f} "
            f"| {row['abs_logit_diff']:.6e} | {row['float32_gap_logit']:.6e} | {row['demo_verdict']} |"
        )
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return payload


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Kiểm tra parity demo theo tiêu chí D034 trên 8 mẫu closed_dev.")
    parser.add_argument("--model-id", default=None, help="Ghi đè model_id (tùy chọn).")
    parser.add_argument(
        "--keep-wav-dir",
        type=Path,
        default=None,
        help="Thư mục tùy chọn để giữ lại 8 tệp WAV 16 kHz tạm phục vụ kiểm tra CLI/HTTP.",
    )
    args = parser.parse_args(argv)

    payload = run_parity_check(model_id=args.model_id, keep_wav_dir=args.keep_wav_dir)
    parity = payload["parity_d034"]
    print(
        f"[PARITY] model_id={payload['model_id']} | passed={parity['passed']} | "
        f"max_abs_logit_diff={parity['max_abs_logit_difference']:.6e} | "
        f"flips={parity['decision_flips']} (outside_0_05={parity['flips_outside_0_05_margin']})"
    )
    return 0 if parity["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
