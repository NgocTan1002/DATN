"""Kiểm thử đơn vị cho script chấm phép thử ngoài phân bố OOD-01 (không dùng checkpoint thật)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from torch import nn

from app.inference import DemoModelInfo
from scripts.score_ood_probe import (
    METADATA_COLUMNS,
    WILSON_Z_95,
    build_ood_model_specs,
    main,
    run_ood_probe,
    validate_ood_dataset,
    wilson_ci_95,
)


class _ConstantLogitModel(nn.Module):
    """Mô hình giả trả về cùng một raw logit cho mọi cửa sổ."""

    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = float(logit)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.full((waveform.shape[0],), self.logit, dtype=torch.float32)


def _write_sine_wav(
    path: Path,
    *,
    duration_s: float = 2.0,
    sample_rate: int = 16_000,
    freq_hz: float = 300.0,
    amp: float = 0.25,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    wave = amp * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)
    sf.write(str(path), wave, sample_rate, subtype="FLOAT")


def _write_metadata_csv(
    path: Path,
    rows: list[dict[str, object]],
    *,
    columns: tuple[str, ...] = METADATA_COLUMNS,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _sample_row(
    file: str,
    group: str = "A",
    expected: str = "bonafide",
    speaker: str = "S1",
    device: str = "phone_a",
    condition: str = "A1_quiet",
    engine: str = "human",
    voice: str = "S1",
    sentence_id: int | str = 1,
    note: str = "",
) -> dict[str, object]:
    return {
        "file": file,
        "group": group,
        "expected": expected,
        "speaker": speaker,
        "device": device,
        "condition": condition,
        "engine": engine,
        "voice": voice,
        "sentence_id": sentence_id,
        "note": note,
    }


def _make_model_info(model_id: str, family: str, threshold: float, dev_eer: float) -> DemoModelInfo:
    return DemoModelInfo(
        model_id=model_id,
        family=family,
        dev_eer=dev_eer,
        decision_threshold=threshold,
        checkpoint_relpath=f"checkpoints/{model_id}.pt",
        checkpoint_path=Path(f"checkpoints/{model_id}.pt"),
        checkpoint_sha256="a" * 64,
        source_report=f"reports/{model_id}.json",
        registry_path=Path("reports/model_registry_v1.json"),
        training_seed=2026,
    )


class WilsonCITests(unittest.TestCase):
    def test_wilson_ci_matches_hand_calculated_values(self) -> None:
        z = WILSON_Z_95
        z2 = z * z

        # 0/10 -> lower = 0.0, upper = (z^2 / 10) / (1 + z^2 / 10)
        lo0, hi0 = wilson_ci_95(0, 10)
        expected_hi0 = (z2 / 10.0) / (1.0 + z2 / 10.0)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, expected_hi0, places=12)

        # 5/10 -> 0.5 ± (z * sqrt(0.025 + z^2 / 400)) / (1 + z^2 / 10)
        lo5, hi5 = wilson_ci_95(5, 10)
        margin5 = (z * math.sqrt(0.25 / 10.0 + z2 / 400.0)) / (1.0 + z2 / 10.0)
        self.assertAlmostEqual(lo5, 0.5 - margin5, places=12)
        self.assertAlmostEqual(hi5, 0.5 + margin5, places=12)

        # 10/10 -> lower = 1 / (1 + z^2 / 10), upper = 1.0
        lo10, hi10 = wilson_ci_95(10, 10)
        expected_lo10 = 1.0 / (1.0 + z2 / 10.0)
        self.assertAlmostEqual(lo10, expected_lo10, places=12)
        self.assertEqual(hi10, 1.0)


class OodMetadataValidationTests(unittest.TestCase):
    def test_valid_metadata_and_validate_only_does_not_load_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "ood_probe"
            _write_sine_wav(data_dir / "a1.wav")
            _write_sine_wav(data_dir / "b1.wav")
            _write_sine_wav(data_dir / "c1.wav")
            _write_sine_wav(data_dir / "d1.wav")
            meta_path = data_dir / "metadata.csv"
            _write_metadata_csv(
                meta_path,
                [
                    _sample_row("a1.wav", "A", "bonafide", "S1", "phone", "A1_quiet", "human", "S1", 1),
                    _sample_row("b1.wav", "B", "spoof", "S10", "none", "tts_clean", "edge_tts", "HoaiMy", 2),
                    _sample_row("c1.wav", "C", "spoof", "S1", "phone", "replay", "replay", "S1", 3),
                    _sample_row("d1.wav", "D", "bonafide", "S1", "phone", "zalo_codec", "human", "S1", 10),
                ],
            )

            records, sha, counts = validate_ood_dataset(data_dir, meta_path)
            self.assertEqual(len(records), 4)
            self.assertEqual(counts, {"A": 1, "B": 1, "C": 1, "D": 1})
            self.assertEqual(sha, hashlib.sha256(meta_path.read_bytes()).hexdigest())

            out_buf = io.StringIO()
            with patch("scripts.score_ood_probe.build_ood_model_specs") as mock_specs:
                res = run_ood_probe(
                    data_dir=data_dir,
                    validate_only=True,
                    log_stream=out_buf,
                )
            mock_specs.assert_not_called()
            self.assertTrue(res["validate_only"])
            self.assertEqual(res["total_files"], 4)
            self.assertIn("A=1, B=1, C=1, D=1", out_buf.getvalue())

    def test_rejects_invalid_metadata_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Chỉ có tiêu đề, rỗng dữ liệu
            d_empty = root / "empty_rows"
            d_empty.mkdir()
            _write_metadata_csv(d_empty / "metadata.csv", [])
            with self.assertRaisesRegex(ValueError, "không có dòng dữ liệu"):
                validate_ood_dataset(d_empty, d_empty / "metadata.csv")

            # 2. Thiếu cột
            d_cols = root / "bad_cols"
            _write_sine_wav(d_cols / "a1.wav")
            _write_metadata_csv(
                d_cols / "metadata.csv",
                [{"file": "a1.wav", "group": "A"}],
                columns=("file", "group"),
            )
            with self.assertRaisesRegex(ValueError, "thiếu cột"):
                validate_ood_dataset(d_cols, d_cols / "metadata.csv")

            # 3. Group sai
            d_grp = root / "bad_group"
            _write_sine_wav(d_grp / "a1.wav")
            _write_metadata_csv(d_grp / "metadata.csv", [_sample_row("a1.wav", group="E")])
            with self.assertRaisesRegex(ValueError, "group"):
                validate_ood_dataset(d_grp, d_grp / "metadata.csv")

            # 4. expected mâu thuẫn với group (A->spoof, B->bonafide)
            d_exp = root / "bad_expected"
            _write_sine_wav(d_exp / "a1.wav")
            _write_metadata_csv(
                d_exp / "metadata.csv",
                [_sample_row("a1.wav", group="A", expected="spoof")],
            )
            with self.assertRaisesRegex(ValueError, "mâu thuẫn"):
                validate_ood_dataset(d_exp, d_exp / "metadata.csv")

            _write_metadata_csv(
                d_exp / "metadata.csv",
                [_sample_row("a1.wav", group="B", expected="bonafide")],
            )
            with self.assertRaisesRegex(ValueError, "mâu thuẫn"):
                validate_ood_dataset(d_exp, d_exp / "metadata.csv")

            # 5. sentence_id ngoài 1..10
            d_sid = root / "bad_sid"
            _write_sine_wav(d_sid / "a1.wav")
            _write_metadata_csv(
                d_sid / "metadata.csv",
                [_sample_row("a1.wav", sentence_id=11)],
            )
            with self.assertRaisesRegex(ValueError, "sentence_id"):
                validate_ood_dataset(d_sid, d_sid / "metadata.csv")

            # 6. speaker không đúng dạng S1, S2...
            d_spk = root / "bad_spk"
            _write_sine_wav(d_spk / "a1.wav")
            _write_metadata_csv(
                d_spk / "metadata.csv",
                [_sample_row("a1.wav", speaker="NguyenA")],
            )
            with self.assertRaisesRegex(ValueError, "speaker"):
                validate_ood_dataset(d_spk, d_spk / "metadata.csv")

            # 7. Thiếu tệp audio
            d_missing = root / "missing_file"
            d_missing.mkdir()
            _write_metadata_csv(
                d_missing / "metadata.csv",
                [_sample_row("missing.wav")],
            )
            with self.assertRaisesRegex(FileNotFoundError, "không tìm thấy tệp âm thanh"):
                validate_ood_dataset(d_missing, d_missing / "metadata.csv")

            # 8. Trùng file (./a1.wav và a1.wav)
            d_dup = root / "dup_file"
            _write_sine_wav(d_dup / "a1.wav")
            _write_metadata_csv(
                d_dup / "metadata.csv",
                [_sample_row("a1.wav"), _sample_row("./a1.wav", sentence_id=2)],
            )
            with self.assertRaisesRegex(ValueError, "trùng lặp"):
                validate_ood_dataset(d_dup, d_dup / "metadata.csv")

            # 9. Tệp thừa trong thư mục chưa có trong metadata.csv
            d_extra = root / "extra_file"
            _write_sine_wav(d_extra / "a1.wav")
            _write_sine_wav(d_extra / "unlisted.wav")
            _write_metadata_csv(
                d_extra / "metadata.csv",
                [_sample_row("a1.wav")],
            )
            with self.assertRaisesRegex(ValueError, "tệp âm thanh thừa"):
                validate_ood_dataset(d_extra, d_extra / "metadata.csv")

            # 10. Đường dẫn chứa closed_test
            d_closed = root / "closed_test_dir"
            _write_sine_wav(d_closed / "a1.wav")
            _write_metadata_csv(
                d_closed / "metadata.csv",
                [_sample_row("a1.wav")],
            )
            with self.assertRaisesRegex(ValueError, "closed_test"):
                validate_ood_dataset(d_closed, d_closed / "metadata.csv")

    def test_cli_validate_only_fails_with_nonzero_on_header_only_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "empty_ood"
            data_dir.mkdir()
            _write_metadata_csv(data_dir / "metadata.csv", [])
            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                code = main(["--validate-only", "--data-dir", str(data_dir)])
            self.assertNotEqual(code, 0)
            self.assertIn("metadata.csv", err_buf.getvalue())


class OodScoringAndSummaryTests(unittest.TestCase):
    def test_model_specs_read_thresholds_from_registry_and_x1a_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_v1 = root / "reg_v1.json"
            reg_s2 = root / "reg_s2.json"

            ckpt_s2 = root / "s2_2027.pt"
            ckpt_x1 = root / "x1_2026.pt"
            ckpt_x1a = root / "x1a_best" / "g-x1a" / "checkpoint.pt"
            ckpt_s2.write_bytes(b"s2")
            ckpt_x1.write_bytes(b"x1")
            ckpt_x1a.parent.mkdir(parents=True, exist_ok=True)
            ckpt_x1a.write_bytes(b"x1a")

            sha_s2 = hashlib.sha256(ckpt_s2.read_bytes()).hexdigest()
            sha_x1 = hashlib.sha256(ckpt_x1.read_bytes()).hexdigest()
            sha_x1a = hashlib.sha256(ckpt_x1a.read_bytes()).hexdigest()

            reg_s2.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "model_id": "scale2-X1-L8-lr3e-5-seed2027",
                                "family": "X1-scale2",
                                "status": "present",
                                "dev_eer": 0.0024,
                                "decision_threshold": 0.0578,
                                "checkpoint": "s2_2027.pt",
                                "checkpoint_sha256": sha_s2,
                                "source_report": "s2.json",
                                "training_seed": 2027,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            reg_v1.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "model_id": "X1-L8-lr3e-5-seed2026",
                                "family": "X1",
                                "status": "present",
                                "dev_eer": 0.0081,
                                "decision_threshold": 0.00016,
                                "checkpoint": "x1_2026.pt",
                                "checkpoint_sha256": sha_x1,
                                "source_report": "x1.json",
                                "training_seed": 2026,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            latest_path = root / "x1a_best" / "LATEST.json"
            latest_path.write_text(
                json.dumps(
                    {
                        "best": {
                            "generation": "g-x1a",
                            "checkpoint_sha256": sha_x1a,
                        }
                    }
                ),
                encoding="utf-8",
            )
            report_path = root / "x1a_report.json"
            report_path.write_text(
                json.dumps(
                    {
                        "status": "early_stopped",
                        "use_test": False,
                        "development_samples": 38777,
                        "identity": {
                            "run_id": "X1-L8-lr3e-5-aug",
                            "train_augmentation": {"decision": "D038"},
                        },
                        "controller": {
                            "best": {
                                "epoch": 2,
                                "generation": "g-x1a",
                                "development": {
                                    "eer": 0.0147,
                                    "decision_threshold": 0.0958,
                                    "threshold_source": "development_eer",
                                },
                            }
                        },
                        "checkpoints": {
                            "best": {
                                "generation": "g-x1a",
                                "checkpoint_sha256": sha_x1a,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            specs = build_ood_model_specs(
                registry_paths=(reg_v1, reg_s2),
                x1a_latest_path=latest_path,
                x1a_report_path=report_path,
                root_dir=root,
            )
            self.assertEqual(
                [s["info"].model_id for s in specs],
                [
                    "scale2-X1-L8-lr3e-5-seed2027",
                    "X1-L8-lr3e-5-seed2026",
                    "X1-L8-lr3e-5-aug-seed2026",
                ],
            )
            self.assertAlmostEqual(specs[0]["info"].decision_threshold, 0.0578)
            self.assertAlmostEqual(specs[1]["info"].decision_threshold, 0.00016)
            self.assertAlmostEqual(specs[2]["info"].decision_threshold, 0.0958)
            self.assertEqual(specs[2]["threshold_source"], "development_eer")

    def test_scoring_aggregates_groups_and_excludes_corrupted_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "ood_data"
            _write_sine_wav(data_dir / "a_good.wav", duration_s=2.0)
            _write_sine_wav(data_dir / "b_tts.wav", duration_s=5.0)
            _write_sine_wav(data_dir / "c_replay.wav", duration_s=2.5)
            corrupt_path = data_dir / "a_corrupt.wav"
            corrupt_path.write_bytes(b"NOT_A_VALID_WAV_FILE")

            _write_metadata_csv(
                data_dir / "metadata.csv",
                [
                    _sample_row("a_good.wav", "A", "bonafide", "S1", "phone_a", "A1_quiet", "human", "S1", 1),
                    _sample_row("a_corrupt.wav", "A", "bonafide", "S1", "phone_a", "A1_quiet", "human", "S1", 2),
                    _sample_row("b_tts.wav", "B", "spoof", "S10", "none", "tts_clean", "edge_tts", "HoaiMy", 3),
                    _sample_row("c_replay.wav", "C", "spoof", "S1", "laptop_phone", "replay", "replay", "S1", 4),
                ],
            )

            # sigmoid(-2.0) = 0.119202922...
            # m1 threshold = 0.5 -> p=0.1192 < 0.5 -> dự đoán bonafide (A đúng, B sai, C sai -> 1/3 đúng)
            # m2 threshold = 0.05 -> p=0.1192 >= 0.05 -> dự đoán spoof (A sai, B đúng, C đúng -> 2/3 đúng)
            m1_info = _make_model_info("m1", "X1-scale2", threshold=0.5, dev_eer=0.0024)
            m2_info = _make_model_info("m2", "X1", threshold=0.05, dev_eer=0.0081)
            specs = [
                {"info": m1_info, "threshold_source": "development_eer (registry)", "threshold_source_path": "r1.json"},
                {"info": m2_info, "threshold_source": "development_eer (registry)", "threshold_source_path": "r2.json"},
            ]

            report_json = root / "out" / "ood.json"
            report_md = root / "out" / "ood.md"

            payload = run_ood_probe(
                data_dir=data_dir,
                report_json=report_json,
                report_md=report_md,
                model_specs_override=specs,
                model_loader=lambda info: _ConstantLogitModel(-2.0),
                root_dir=root,
                log_stream=io.StringIO(),
            )

            self.assertEqual(payload["identity"]["total_metadata_files"], 4)
            self.assertEqual(payload["identity"]["scored_files"], 3)
            self.assertEqual(payload["identity"]["excluded_files"], 1)
            self.assertEqual(payload["excluded"][0]["file"], "a_corrupt.wav")

            sum_m1 = payload["summary"]["m1"]
            self.assertEqual(sum_m1["overall"]["n"], 3)
            self.assertEqual(sum_m1["overall"]["n_correct"], 1)
            self.assertAlmostEqual(sum_m1["overall"]["accuracy"], 1.0 / 3.0, places=6)
            self.assertAlmostEqual(sum_m1["by_group"]["A"]["fpr"], 0.0, places=6)
            self.assertAlmostEqual(sum_m1["by_group"]["B"]["miss_rate"], 1.0, places=6)
            self.assertEqual(sum_m1["by_engine"]["edge_tts"]["n_correct"], 0)

            sum_m2 = payload["summary"]["m2"]
            self.assertEqual(sum_m2["overall"]["n_correct"], 2)
            self.assertAlmostEqual(sum_m2["by_group"]["A"]["fpr"], 1.0, places=6)
            self.assertAlmostEqual(sum_m2["by_group"]["B"]["miss_rate"], 0.0, places=6)

            self.assertTrue(report_json.is_file())
            self.assertTrue(report_md.is_file())
            md_text = report_md.read_text(encoding="utf-8")
            self.assertIn("a_corrupt.wav", md_text)
            self.assertIn("## Diễn giải và giới hạn", md_text)
            self.assertIn("không phải EER", md_text)
            self.assertIn("b_tts.wav", md_text)
            self.assertIn("a_good.wav", md_text)


if __name__ == "__main__":
    unittest.main()
