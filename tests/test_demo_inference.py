"""Kiểm thử đơn vị cho chương trình minh họa (không dùng model thật, không đọc closed_test)."""

from __future__ import annotations

import hashlib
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

from app.inference import (
    MAX_DURATION_S,
    decode_audio,
    load_demo_audio_config,
    load_demo_model,
    make_windows,
    predict_file,
    preprocess_waveform_for_demo,
    resample_to_target,
    select_demo_model,
    to_mono,
)
from app.server import DemoApplication, _extract_uploaded_audio
from src.data.xlsr import apply_xlsr_waveform_normalization


class _FakeWindowModel(nn.Module):
    """Mô hình giả trả về logit theo danh sách chỉ định hoặc phụ thuộc đầu vào."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self._logits = logits
        self.calls: list[torch.Tensor] = []

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        self.calls.append(waveform.detach().clone())
        start = sum(c.shape[0] for c in self.calls[:-1])
        end = start + waveform.shape[0]
        return torch.tensor(self._logits[start:end], dtype=torch.float32)


class _TinyBackbone(nn.Module):
    """Backbone Wav2Vec2 tối giản cho kiểm thử nạp checkpoint và SHA."""

    def __init__(self, num_layers: int = 8, hidden_size: int = 4) -> None:
        super().__init__()

        class _Config:
            def __init__(self, h: int) -> None:
                self.hidden_size = h
                self.add_adapter = False

        class _Encoder(nn.Module):
            def __init__(self, n_layers: int, h: int) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(h, h) for _ in range(n_layers)])

        self.config = _Config(hidden_size)
        self.encoder = _Encoder(num_layers, hidden_size)
        self.frozen_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, waveform: torch.Tensor, return_dict: bool = True) -> object:
        raise NotImplementedError


def _make_fake_model_info(
    *,
    model_id: str = "fake-X1",
    threshold: float = 0.5,
    checkpoint_path: Path | None = None,
    checkpoint_sha256: str = "0" * 64,
):
    from app.inference import DemoModelInfo

    return DemoModelInfo(
        model_id=model_id,
        family="X1",
        dev_eer=0.005,
        decision_threshold=threshold,
        checkpoint_relpath="checkpoints/fake.pt",
        checkpoint_path=checkpoint_path or Path("checkpoints/fake.pt"),
        checkpoint_sha256=checkpoint_sha256,
        source_report="reports/fake.json",
        registry_path=Path("reports/model_registry_v1.json"),
    )


class DemoWindowAndAudioTests(unittest.TestCase):
    def test_make_windows_exact_protocol_cases(self) -> None:
        cfg = load_demo_audio_config()
        # Tệp ngắn (< 4s)
        self.assertEqual(make_windows(16_000, cfg), [(0, 16_000)])
        # Đúng 4s
        self.assertEqual(make_windows(64_000, cfg), [(0, 64_000)])
        # 4s + 1 mẫu -> thêm cửa sổ kết thúc đúng cuối tệp
        self.assertEqual(make_windows(64_001, cfg), [(0, 64_000), (1, 64_001)])
        # 6s -> 2 cửa sổ vừa khít, không trùng lặp thừa
        self.assertEqual(make_windows(96_000, cfg), [(0, 64_000), (32_000, 96_000)])
        # 7s -> 3 cửa sổ, cửa sổ cuối kết thúc tại 112_000
        self.assertEqual(
            make_windows(112_000, cfg),
            [(0, 64_000), (32_000, 96_000), (48_000, 112_000)],
        )
        # 10s -> 4 cửa sổ vừa khít
        self.assertEqual(
            make_windows(160_000, cfg),
            [(0, 64_000), (32_000, 96_000), (64_000, 128_000), (96_000, 160_000)],
        )

    def test_window_parameters_read_from_audio_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_cfg_path = Path(tmp) / "audio.json"
            payload = {
                "waveform": {
                    "target_sample_rate_hz": 16000,
                    "amplitude_policy": {
                        "peak_target": 0.95,
                        "rms_target_dbfs": -25.0,
                        "minimum_input_rms_dbfs": -50.0,
                        "numeric_epsilon": 1e-8,
                    },
                },
                "segmentation": {"samples": 32000},
                "demo_inference": {
                    "window_seconds": 2.0,
                    "hop_seconds": 1.0,
                    "include_final_window": True,
                    "file_score_aggregation": "mean_window_probability",
                    "report_max_window": True,
                    "threshold_source": "closed_dev",
                },
            }
            custom_cfg_path.write_text(json.dumps(payload), encoding="utf-8")
            cfg = load_demo_audio_config(custom_cfg_path)
            self.assertEqual(cfg.window_samples, 32_000)
            self.assertEqual(cfg.hop_samples, 16_000)
            self.assertEqual(
                make_windows(48_001, cfg),
                [(0, 32_000), (16_000, 48_000), (16_001, 48_001)],
            )

    def test_to_mono_averages_stereo_channels(self) -> None:
        stereo = torch.tensor([[0.2, 0.6], [-0.4, 0.2], [0.5, -0.5]], dtype=torch.float32)
        mono = to_mono(stereo)
        expected = torch.tensor([0.4, -0.1, 0.0], dtype=torch.float32)
        self.assertEqual(mono.shape, (3,))
        self.assertTrue(torch.allclose(mono, expected, atol=1e-6))

    def test_resample_44100_to_16000_expected_sample_count(self) -> None:
        n_in = 44_100  # 1.0 giây ở 44.1 kHz
        t = torch.linspace(0.0, 1.0, n_in, dtype=torch.float32)
        wave = 0.2 * torch.sin(2.0 * math.pi * 440.0 * t)
        resampled = resample_to_target(wave, 44_100, 16_000)
        self.assertEqual(resampled.dtype, torch.float32)
        self.assertEqual(resampled.ndim, 1)
        self.assertEqual(resampled.numel(), 16_000)

    def test_peak_applied_on_full_waveform_before_windowing(self) -> None:
        cfg = load_demo_audio_config()
        # 6 giây: 4s đầu biên độ đỉnh 0.2, 2s cuối có đỉnh 0.8
        n = 96_000
        t = torch.arange(n, dtype=torch.float32) / 16_000.0
        wave = 0.2 * torch.sin(2.0 * math.pi * 220.0 * t)
        wave[70_000:80_000] = 0.8 * torch.sin(2.0 * math.pi * 220.0 * t[70_000:80_000])

        full_peak, windows, batch, near_silence, warnings = preprocess_waveform_for_demo(
            wave, 16_000, cfg
        )
        self.assertFalse(near_silence)
        self.assertEqual(warnings, [])
        self.assertEqual(windows, [(0, 64_000), (32_000, 96_000)])
        self.assertAlmostEqual(float(full_peak.abs().max()), 0.95, places=5)
        # Cửa sổ 0 chỉ chứa biên độ nhỏ nên peak sau gain toàn tệp phải nhỏ hơn 0.95 nhiều (~0.2375)
        win0_scaled_peak = float(full_peak[0:64_000].abs().max())
        self.assertLess(win0_scaled_peak, 0.30)
        expected_win0 = apply_xlsr_waveform_normalization(
            full_peak[0:64_000].unsqueeze(0),
            "processor_zero_mean_unit_variance",
        ).squeeze(0)
        self.assertTrue(torch.allclose(batch[0], expected_win0, atol=1e-6))

    def test_short_file_uses_repeat_then_trim_in_preprocess(self) -> None:
        cfg = load_demo_audio_config()
        wave = torch.linspace(-0.5, 0.5, 20_000, dtype=torch.float32)
        full_peak, windows, batch, _, _ = preprocess_waveform_for_demo(wave, 16_000, cfg)
        self.assertEqual(windows, [(0, 20_000)])
        self.assertEqual(batch.shape, (1, 64_000))
        self.assertAlmostEqual(float(full_peak.abs().max()), 0.95, places=5)


class DemoPredictAndValidationTests(unittest.TestCase):
    def test_predict_file_mean_max_window_and_threshold_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sample_6s.wav"
            # 6 giây @ 16 kHz -> 2 cửa sổ
            t = np.arange(96_000, dtype=np.float32) / 16_000.0
            audio = 0.3 * np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32)
            sf.write(str(wav_path), audio, 16_000, subtype="FLOAT")

            # Logit [0.0, 2.0] -> p = [0.5, sigmoid(2.0)=0.880797...] -> TB = 0.6903985...
            logits = [0.0, 2.0]
            expected_probs = [float(torch.sigmoid(torch.tensor(v))) for v in logits]
            expected_mean = sum(expected_probs) / 2.0

            model_exact = _FakeWindowModel(logits)
            info_exact = _make_fake_model_info(threshold=expected_mean)
            res_exact = predict_file(wav_path, model_exact, info_exact)
            self.assertEqual(res_exact["n_windows"], 2)
            self.assertAlmostEqual(res_exact["file_score"], expected_mean, places=6)
            self.assertEqual(res_exact["max_window"]["index"], 1)
            self.assertAlmostEqual(
                res_exact["max_window"]["p_spoof"], expected_probs[1], places=6
            )
            # Đúng bằng threshold -> "Giả mạo"
            self.assertEqual(res_exact["verdict"], "Giả mạo")

            # Cao hơn một chút -> "Thật"
            model_below = _FakeWindowModel(logits)
            info_below = _make_fake_model_info(threshold=expected_mean + 1e-4)
            res_below = predict_file(wav_path, model_below, info_below)
            self.assertEqual(res_below["verdict"], "Thật")

    def test_near_silence_adds_warning_and_still_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "quiet.wav"
            # RMS ~ 1e-4 -> -80 dBFS (< -50 dBFS -> near_silence=True)
            audio = np.full(16_000, 1e-4, dtype=np.float32)
            sf.write(str(wav_path), audio, 16_000, subtype="FLOAT")

            model = _FakeWindowModel([-2.0])
            info = _make_fake_model_info(threshold=0.5)
            res = predict_file(wav_path, model, info)
            self.assertTrue(res["near_silence"])
            self.assertTrue(len(res["warnings"]) >= 1)
            self.assertEqual(res["verdict"], "Thật")

    def test_rejects_unsupported_format_empty_nan_long_and_closed_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Định dạng lạ
            bad_ext = root / "clip.txt"
            bad_ext.write_text("not audio", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "không được hỗ trợ"):
                decode_audio(bad_ext)

            # Tệp rỗng
            empty_wav = root / "empty.wav"
            sf.write(str(empty_wav), np.zeros((0,), dtype=np.float32), 16_000)
            with self.assertRaisesRegex(ValueError, "rỗng"):
                decode_audio(empty_wav)

            # NaN trong waveform
            nan_wav = root / "nan.wav"
            sf.write(
                str(nan_wav),
                np.array([0.1, np.nan, -0.1], dtype=np.float32),
                16_000,
                subtype="FLOAT",
            )
            with self.assertRaisesRegex(ValueError, "NaN"):
                decode_audio(nan_wav)

            # Quá 120 giây (121 giây @ 8000 Hz)
            long_wav = root / "too_long.wav"
            sf.write(
                str(long_wav),
                np.zeros(int((MAX_DURATION_S + 1.0) * 8000), dtype=np.float32),
                8000,
            )
            with self.assertRaisesRegex(ValueError, "giới hạn tối đa"):
                decode_audio(long_wav)

            # Đường dẫn chứa closed_test
            test_path = root / "closed_test" / "sample.wav"
            with self.assertRaisesRegex(ValueError, "closed_test"):
                decode_audio(test_path)
            with self.assertRaisesRegex(ValueError, "closed_test"):
                predict_file(test_path, _FakeWindowModel([0.0]), _make_fake_model_info())


class DemoModelSelectionAndShaTests(unittest.TestCase):
    def test_select_demo_model_picks_lowest_dev_eer_x1_and_excludes_others(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_v1 = root / "reg_v1.json"
            reg_s2 = root / "reg_s2.json"

            reg_v1.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "model_id": "B0-v2-seed2028",
                                "family": "B0-v2",
                                "status": "present",
                                "dev_eer": 0.0001,
                                "decision_threshold": 0.1,
                                "checkpoint": "checkpoints/b0.pt",
                                "checkpoint_sha256": "a" * 64,
                            },
                            {
                                "model_id": "X1-L8-lr3e-5-lp7k-seed2026",
                                "family": "X1R",
                                "status": "present",
                                "dev_eer": 0.0002,
                                "decision_threshold": 0.2,
                                "checkpoint": "checkpoints/x1r.pt",
                                "checkpoint_sha256": "b" * 64,
                            },
                            {
                                "model_id": "X1-L8-lr3e-5-seed2028",
                                "family": "X1",
                                "status": "present",
                                "dev_eer": 0.0066,
                                "decision_threshold": 0.1268,
                                "checkpoint": "checkpoints/x1_2028.pt",
                                "checkpoint_sha256": "c" * 64,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            reg_s2.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "model_id": "scale2-X1-L8-lr3e-5-seed2026",
                                "family": "X1-scale2",
                                "status": "missing",
                                "dev_eer": 0.0005,
                                "decision_threshold": 0.3,
                                "checkpoint": "checkpoints/s2_2026.pt",
                                "checkpoint_sha256": "d" * 64,
                            },
                            {
                                "model_id": "scale2-X1-L8-lr3e-5-seed2027",
                                "family": "X1-scale2",
                                "status": "present",
                                "dev_eer": 0.002395,
                                "decision_threshold": 0.057825,
                                "checkpoint": "checkpoints/s2_2027.pt",
                                "checkpoint_sha256": "e" * 64,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            chosen = select_demo_model((reg_v1, reg_s2), root_dir=root)
            self.assertEqual(chosen.model_id, "scale2-X1-L8-lr3e-5-seed2027")
            self.assertAlmostEqual(chosen.decision_threshold, 0.057825)

            # Ghi đè --model-id hợp lệ
            override = select_demo_model(
                (reg_v1, reg_s2),
                model_id="X1-L8-lr3e-5-seed2028",
                root_dir=root,
            )
            self.assertEqual(override.model_id, "X1-L8-lr3e-5-seed2028")

            # Từ chối --model-id không thuộc họ X1
            with self.assertRaisesRegex(ValueError, "không thuộc họ X1"):
                select_demo_model(
                    (reg_v1, reg_s2),
                    model_id="X1-L8-lr3e-5-lp7k-seed2026",
                    root_dir=root,
                )

    def test_load_demo_model_rejects_sha_mismatch_and_loads_matching_fake_ckpt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = root / "weights"
            weights_dir.mkdir()
            ckpt_path = root / "fake.pt"

            from src.models.xlsr import XLSRBinaryClassifier

            torch.manual_seed(2026)
            ref_model = XLSRBinaryClassifier(
                _TinyBackbone(num_layers=9, hidden_size=4),
                num_unfrozen_layers=8,
                hidden_features=128,
                dropout=0.2,
            )
            trainable = {
                name: param.detach().clone()
                for name, param in ref_model.named_parameters()
                if param.requires_grad
            }
            expected_count = sum(p.numel() for p in trainable.values())
            torch.save({"model": trainable}, ckpt_path)
            actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

            reg_path = root / "reg.json"
            reg_path.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "model_id": "fake-X1",
                                "family": "X1",
                                "status": "present",
                                "dev_eer": 0.01,
                                "decision_threshold": 0.42,
                                "checkpoint": "fake.pt",
                                "checkpoint_sha256": "0" * 64,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_demo_model(
                    registry_paths=(reg_path,),
                    weights_dir=weights_dir,
                    root_dir=root,
                    backbone_loader=lambda *a, **kw: _TinyBackbone(num_layers=9, hidden_size=4),
                    expected_trainable_params=expected_count,
                    log_stream=None,
                )

            # Sửa SHA cho khớp -> nạp thành công
            reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
            reg_data["entries"][0]["checkpoint_sha256"] = actual_sha
            reg_path.write_text(json.dumps(reg_data), encoding="utf-8")

            loaded_model, info = load_demo_model(
                registry_paths=(reg_path,),
                weights_dir=weights_dir,
                root_dir=root,
                backbone_loader=lambda *a, **kw: _TinyBackbone(num_layers=9, hidden_size=4),
                expected_trainable_params=expected_count,
                log_stream=None,
            )
            self.assertEqual(info.model_id, "fake-X1")
            self.assertFalse(loaded_model.training)


class DemoServerHelperTests(unittest.TestCase):
    def test_extract_multipart_and_cleanup_temp_file(self) -> None:
        boundary = "----TestBoundary123"
        wav_bytes = b"RIFF0000WAVEfmt "
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="sub/test.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        name, payload = _extract_uploaded_audio(
            f"multipart/form-data; boundary={boundary}", body
        )
        self.assertEqual(name, "test.wav")
        self.assertEqual(payload, wav_bytes)

    def test_predict_bytes_cleans_up_temp_file(self) -> None:
        cfg = load_demo_audio_config()
        model = _FakeWindowModel([1.0])
        info = _make_fake_model_info(threshold=0.5)
        app = DemoApplication(model, info, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            src_wav = Path(tmp) / "in.wav"
            sf.write(str(src_wav), np.ones(16_000, dtype=np.float32) * 0.1, 16_000, subtype="FLOAT")
            wav_bytes = src_wav.read_bytes()

        created_temps: list[Path] = []
        orig_ntf = tempfile.NamedTemporaryFile

        def tracking_ntf(*args, **kwargs):
            handle = orig_ntf(*args, **kwargs)
            created_temps.append(Path(handle.name))
            return handle

        with patch("app.server.tempfile.NamedTemporaryFile", side_effect=tracking_ntf):
            result = app.predict_bytes("demo_clip.wav", wav_bytes)

        self.assertEqual(result["file"], "demo_clip.wav")
        self.assertEqual(result["verdict"], "Giả mạo")
        self.assertEqual(len(created_temps), 1)
        self.assertFalse(created_temps[0].exists())


if __name__ == "__main__":
    unittest.main()
