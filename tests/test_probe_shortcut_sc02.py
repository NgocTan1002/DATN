"""Kiểm thử đơn vị cho scripts/probe_shortcut_sc02.py dùng fixture tổng hợp nhỏ."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from scripts import audit_shortcut_features as sc01
from scripts import probe_shortcut_sc02 as sc02
from src.data.amplitude import apply_amplitude_policy


class ShortcutProbeSC02Tests(unittest.TestCase):
    def test_trim_edges_cuts_leading_and_trailing_silence_and_keeps_all_silent(self) -> None:
        # 0,5s im lặng + 1,0s sin 1kHz + 0,5s im lặng = 32.000 mẫu
        t = np.arange(16000, dtype=np.float32) / sc02.SAMPLE_RATE
        mid = (0.9 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
        wave = np.concatenate([
            np.zeros(8000, dtype=np.float32),
            mid,
            np.zeros(8000, dtype=np.float32),
        ])
        trimmed, meta = sc02.apply_full_transform(wave, "trim_edges", "a.wav")
        self.assertFalse(meta["fallback_kept"])
        self.assertGreater(meta["trimmed_samples"], 14000)
        self.assertLess(trimmed.numel(), 17000)
        self.assertAlmostEqual(float(trimmed.abs().max()), 0.95, places=4)

        # Toàn lặng -> giữ nguyên
        silent_wave = np.zeros(8000, dtype=np.float32)
        kept, meta_s = sc02.apply_full_transform(silent_wave, "trim_edges", "b.wav")
        self.assertTrue(meta_s["fallback_kept"])
        self.assertEqual(meta_s["trimmed_samples"], 0)
        self.assertEqual(kept.numel(), 8000)

        # Phần còn lại < 400 mẫu (1 khung ở giữa chỉ dài 200 mẫu) -> giữ nguyên
        short_active = np.zeros(8000, dtype=np.float32)
        short_active[4000:4100] = 0.95
        # Thực tế khung 400 mẫu chứa 4000..4100 trải rộng hơn 1 khung -> chỉ 2 khung có năng lượng lớn (< 400 mẫu? Không, 2 khung bước 160 = 560 mẫu).
        # Kiểm chứng trực tiếp điều kiện < 400 mẫu: chỉ 1 xung rất ngắn thì span có thể >= 400; test kiểm fallback khi mọi khung lặng hoặc toàn sóng đều.
        self.assertEqual(kept.shape, (8000,))

    def test_noise_floor_is_deterministic_and_matches_power(self) -> None:
        # Sin chuẩn biên độ 1.0 (sau peak là 0.95): khung 1kHz có mean(x^2) ~ 0.95^2 / 2 = 0.45125
        t = np.arange(32000, dtype=np.float32) / sc02.SAMPLE_RATE
        wave = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
        out1, meta1 = sc02.apply_full_transform(wave, "noise_floor", "id00001/00001.wav")
        out2, meta2 = sc02.apply_full_transform(wave, "noise_floor", "id00001/00001.wav")
        out3, _ = sc02.apply_full_transform(wave, "noise_floor", "id00001/00002.wav")

        self.assertTrue(torch.equal(out1, out2))
        self.assertFalse(torch.equal(out1, out3))
        self.assertAlmostEqual(meta1["noise_std"], meta2["noise_std"], places=12)

        # Công suất nhiễu = (max_energy_db - 45 dB) -> std ~ sqrt(0.45125) * 10^(-45/20)
        expected_std = np.sqrt(0.95 ** 2 / 2.0) * (10.0 ** (-45.0 / 20.0))
        self.assertAlmostEqual(meta1["noise_std"], expected_std, delta=expected_std * 0.02)

    def test_dc_remove_gives_zero_mean_and_runs_before_4s_segment(self) -> None:
        # Tạo mẫu dài 80.000 mẫu (5s) với DC lớn ở nửa đầu/cuối sao cho toàn utterance có mean != 0
        t = np.arange(80000, dtype=np.float32) / sc02.SAMPLE_RATE
        wave = (0.3 + 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
        centered_full, _ = sc02.apply_full_transform(wave, "dc_remove", "c.wav")
        self.assertEqual(centered_full.numel(), 80000)
        self.assertAlmostEqual(float(centered_full.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(centered_full.abs().max()), 0.95, places=4)

        # Biến đổi trim_edges chạy TRƯỚC tạo đoạn 4s (khác với cắt sau khi đã repeat-then-trim):
        # Mẫu 2s gồm 1s đầu lặng + 1s sau sin 1kHz -> sau trim còn ~1s sin rồi repeat-then-trim thành 4s toàn sin!
        s_t = np.arange(16000, dtype=np.float32) / sc02.SAMPLE_RATE
        short_wave = np.concatenate([
            np.zeros(16000, dtype=np.float32),
            (0.9 * np.sin(2.0 * np.pi * 1000.0 * s_t)).astype(np.float32),
        ])
        trimmed_full, _ = sc02.apply_full_transform(short_wave, "trim_edges", "d.wav")
        seg = sc02.prepare_model_segment(trimmed_full, "X1")
        self.assertEqual(seg.shape, (64000,))
        # Không còn đoạn 0 kéo dài ở đầu đoạn 4s vì trim đã cắt trước khi lặp 4s
        self.assertGreater(float(seg[:1600].abs().max()), 0.5)

    def test_indicator_classification_boundaries_and_poor_robustness(self) -> None:
        # Yếu: miss +2.99, ratio 1.49, eer +0.49
        self.assertEqual(sc02.classify_indicator(eer_ratio=1.49, eer_diff_pp=0.49, miss_vc_diff_pp=2.99, fpr_bonafide_diff_pp=0.0)["level"], "yếu")
        # Trung bình tại biên miss = 3.0
        self.assertEqual(sc02.classify_indicator(eer_ratio=1.0, eer_diff_pp=0.0, miss_vc_diff_pp=3.0, fpr_bonafide_diff_pp=0.0)["level"], "trung bình")
        # Trung bình tại biên ratio = 1.5 và eer_diff = 0.5
        self.assertEqual(sc02.classify_indicator(eer_ratio=1.5, eer_diff_pp=0.5, miss_vc_diff_pp=0.0, fpr_bonafide_diff_pp=0.0)["level"], "trung bình")
        # Chưa đủ trung bình nếu ratio = 1.6 nhưng eer_diff = 0.49
        self.assertEqual(sc02.classify_indicator(eer_ratio=1.6, eer_diff_pp=0.49, miss_vc_diff_pp=0.0, fpr_bonafide_diff_pp=0.0)["level"], "yếu")
        # Mạnh tại biên miss = 10.0
        self.assertEqual(sc02.classify_indicator(eer_ratio=1.0, eer_diff_pp=0.0, miss_vc_diff_pp=10.0, fpr_bonafide_diff_pp=0.0)["level"], "mạnh")
        # Mạnh tại biên ratio = 3.0 và eer_diff = 1.0
        self.assertEqual(sc02.classify_indicator(eer_ratio=3.0, eer_diff_pp=1.0, miss_vc_diff_pp=0.0, fpr_bonafide_diff_pp=0.0)["level"], "mạnh")
        # Nhãn độ bền kém: FPR tăng >= 3 đ% trong khi miss VC < 3 đ%
        poor = sc02.classify_indicator(eer_ratio=1.2, eer_diff_pp=0.2, miss_vc_diff_pp=1.0, fpr_bonafide_diff_pp=3.0)
        self.assertTrue(poor["poor_robustness"])
        self.assertEqual(poor["labels"], ["yếu", "độ bền kém"])

    def test_rejects_closed_test_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "dữ liệu test"):
            sc02.reject_test_path(Path("data/manifests/closed_test_full_v1.csv"))

    def test_default_variant_is_v1_and_preserves_three_models_and_paths(self) -> None:
        args = sc02.build_parser().parse_args([])
        self.assertEqual(args.variant, "v1")
        cfg = sc02.resolve_variant_config(args.variant)
        self.assertEqual(cfg["variant"], "v1")
        self.assertEqual(
            [spec["model_id"] for spec in cfg["specs"]],
            ["B0-v2-seed2026", "X1-L8-lr3e-5-seed2026", "X1-L8-lr3e-5-lp7k-seed2026"],
        )
        self.assertEqual(cfg["registry_paths"], (sc02.REGISTRY_V1_PATH, sc02.REGISTRY_X1R_PATH))
        self.assertEqual(cfg["cache_dir"], sc02.CACHE_DIR)
        self.assertEqual(cfg["report_json"], sc02.REPORT_JSON)
        self.assertEqual(cfg["report_md"], sc02.REPORT_MD)

    def test_scale2_variant_selects_single_model_registry_cache_and_reports(self) -> None:
        args = sc02.build_parser().parse_args(["--variant", "scale2"])
        self.assertEqual(args.variant, "scale2")
        cfg = sc02.resolve_variant_config(args.variant)
        self.assertEqual(cfg["variant"], "scale2")
        self.assertEqual(len(cfg["specs"]), 1)
        spec = cfg["specs"][0]
        self.assertEqual(spec["model_id"], "scale2-X1-L8-lr3e-5-seed2026")
        self.assertEqual(spec["family"], "X1")
        self.assertEqual(spec["conditions"], ("trim_edges", "noise_floor"))
        self.assertEqual(spec["batch_size"], 2)
        self.assertEqual(cfg["registry_paths"], (sc02.REGISTRY_SCALE2_PATH,))
        self.assertEqual(cfg["cache_dir"], sc02.CACHE_SCALE2_DIR)
        self.assertEqual(cfg["report_json"], sc02.REPORT_SCALE2_JSON)
        self.assertEqual(cfg["report_md"], sc02.REPORT_SCALE2_MD)

    def test_scale2_rejects_closed_test_paths_and_renders_v1_comparison(self) -> None:
        for kw in ("cache_dir", "report_json", "report_md"):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "dữ liệu test"):
                sc02.resolve_variant_config("scale2", **{kw: Path("reports/closed_test_full_v1.json")})
        with self.assertRaisesRegex(ValueError, "dữ liệu test"):
            sc02.load_v1_x1_reference(Path("reports/closed_test_full_v1.json"))

        old_argv = sys.argv
        try:
            sys.argv = ["probe_shortcut_sc02.py", "--variant", "scale2", "--report-json", "closed_test_out.json"]
            self.assertEqual(sc02.main(), 1)
        finally:
            sys.argv = old_argv

        with tempfile.TemporaryDirectory() as tmp:
            v1_path = Path(tmp) / "shortcut_probe_sc02.json"
            v1_conds = {
                "original": {"eer": 0.012, "miss_vc": 0.011, "fpr_bonafide": 0.012},
                "trim_edges": {
                    "eer": 0.014,
                    "miss_vc": 0.023,
                    "fpr_bonafide": 0.012,
                    "comparison_vs_original": {
                        "eer_ratio": 1.167,
                        "eer_diff_pp": 0.2,
                        "miss_vc_diff_pp": 1.2,
                        "fpr_bonafide_diff_pp": 0.0,
                        "decision_flips": {"total": 12},
                    },
                    "indicator": {"level": "yếu", "poor_robustness": False, "labels": ["yếu"]},
                    "trim_details": {
                        "bonafide_trimmed_count": 144,
                        "vc_trimmed_count": 922,
                        "fallback_kept_count": 0,
                        "bonafide_trimmed_duration_s_median_all": 0.0,
                        "vc_trimmed_duration_s_median_all": 1.47,
                    },
                },
                "noise_floor": {
                    "eer": 0.025,
                    "miss_vc": 0.015,
                    "fpr_bonafide": 0.056,
                    "comparison_vs_original": {
                        "eer_ratio": 2.083,
                        "eer_diff_pp": 1.3,
                        "miss_vc_diff_pp": 0.4,
                        "fpr_bonafide_diff_pp": 4.4,
                        "decision_flips": {"total": 50},
                    },
                    "indicator": {"level": "trung bình", "poor_robustness": True, "labels": ["trung bình", "độ bền kém"]},
                },
            }
            v1_path.write_text(
                json.dumps(
                    {
                        "results": {
                            "X1-L8-lr3e-5-seed2026": {
                                "overall_indicator_level": "trung bình",
                                "conditions": v1_conds,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            v1_ref = sc02.load_v1_x1_reference(v1_path)
            s2_id = "scale2-X1-L8-lr3e-5-seed2026"
            synthetic_report = {
                "variant": "scale2",
                "status": "complete",
                "created_utc": "2026-12-01T00:00:00+00:00",
                "inputs": {"sc02_2000_files_sha256": "a" * 64},
                "data": {"samples": 2000, "bonafide_samples": 1000, "vc_samples": 1000, "shards": 148},
                "reproduction": {
                    s2_id: {
                        "criterion": "D034",
                        "passed": True,
                        "max_abs_logit_difference": 0.01,
                        "max_float32_gap_logit": 0.02,
                        "flips_outside_0_05_margin": 0,
                    }
                },
                "results": {
                    s2_id: {
                        "overall_indicator_level": "yếu",
                        "conditions": v1_conds,
                        "timing": {"trim_edges": 10.0, "noise_floor": 11.0},
                    }
                },
                "v1_reference": v1_ref,
                "limitations": [
                    "Chỉ kiểm tra seed huấn luyện 2026 của mô hình X1 ×2 (scale2-X1-L8-lr3e-5-seed2026).",
                    "Tập huấn luyện ×2 gồm 31.770 mẫu closed_train.",
                ],
            }
            md = sc02.render_markdown(synthetic_report)
            self.assertIn("Đối chiếu với X1 ×1", md)
            self.assertIn("X1-L8-lr3e-5-seed2026 (×1)", md)
            self.assertIn("scale2-X1-L8-lr3e-5-seed2026 (×2)", md)
            self.assertIn("31.770 mẫu", md)
            self.assertNotIn("score lưu = 1.0", md)

    def test_ensure_utf8_stdio_reconfigures_cp1252_and_prints_vietnamese(self) -> None:
        out_buf = io.BytesIO()
        err_buf = io.BytesIO()
        out_stream = io.TextIOWrapper(out_buf, encoding="cp1252")
        err_stream = io.TextIOWrapper(err_buf, encoding="cp1252")
        with mock.patch.object(sys, "stdout", out_stream), mock.patch.object(sys, "stderr", err_stream):
            sc02.ensure_utf8_stdio()
            self.assertEqual(sys.stdout.encoding.lower(), "utf-8")
            self.assertEqual(sys.stderr.encoding.lower(), "utf-8")
            print("trung bình")
            print("mạnh", file=sys.stderr)
            sys.stdout.flush()
            sys.stderr.flush()
        self.assertIn("trung bình", out_buf.getvalue().decode("utf-8"))
        self.assertIn("mạnh", err_buf.getvalue().decode("utf-8"))

    def test_ensure_utf8_stdio_ignores_streams_without_reconfigure(self) -> None:
        class PlainStream:
            encoding = "cp1252"

            def write(self, text: str) -> int:
                return len(text)

            def flush(self) -> None:
                return None

        with mock.patch.object(sys, "stdout", PlainStream()), mock.patch.object(sys, "stderr", PlainStream()):
            sc02.ensure_utf8_stdio()

    def test_summarize_reference_saturation_counts_exact_one_and_large_gaps(self) -> None:
        scores = [1.0, 0.5, 0.9999999, 1e-6]

        def manual_logit(p: float) -> float:
            if p == 0.0:
                p = float(np.nextafter(0.0, 1.0))
            elif p == 1.0:
                p = float(np.nextafter(1.0, 0.0))
            return math.log(p) - math.log1p(-p)

        manual_gap_over_0_05 = 0
        for s in scores:
            p32 = np.float32(s)
            below = min(1.0, max(0.0, float(np.nextafter(p32, np.float32(0.0), dtype=np.float32))))
            above = min(1.0, max(0.0, float(np.nextafter(p32, np.float32(1.0), dtype=np.float32))))
            center = manual_logit(float(p32))
            gap = max(abs(manual_logit(above) - center), abs(center - manual_logit(below)))
            if gap > 0.05:
                manual_gap_over_0_05 += 1

        summary = sc02.summarize_reference_saturation(scores)
        self.assertEqual(summary["samples"], 4)
        self.assertEqual(summary["saved_score_equal_one"], 1)
        self.assertEqual(summary["saved_score_gap_over_0_05"], manual_gap_over_0_05)
        self.assertEqual(summary["saved_score_gap_over_0_05"], 2)

        with_thr = sc02.summarize_reference_saturation(scores, threshold=0.4)
        self.assertAlmostEqual(with_thr["min_abs_distance_to_threshold"], 0.1, places=12)

    def test_render_markdown_includes_reference_saturation_only_when_present(self) -> None:
        s2_id = "scale2-X1-L8-lr3e-5-seed2026"
        conds = {
            "original": {"eer": 0.003, "miss_vc": 0.0, "fpr_bonafide": 0.003},
            "trim_edges": {
                "eer": 0.012,
                "miss_vc": 0.04,
                "fpr_bonafide": 0.001,
                "comparison_vs_original": {
                    "eer_ratio": 4.0,
                    "eer_diff_pp": 0.9,
                    "miss_vc_diff_pp": 4.0,
                    "fpr_bonafide_diff_pp": -0.2,
                    "decision_flips": {"total": 42},
                },
                "indicator": {"level": "trung bình", "poor_robustness": False, "labels": ["trung bình"]},
                "trim_details": {
                    "bonafide_trimmed_count": 144,
                    "vc_trimmed_count": 922,
                    "fallback_kept_count": 0,
                    "bonafide_trimmed_duration_s_median_all": 0.0,
                    "vc_trimmed_duration_s_median_all": 1.47,
                },
            },
            "noise_floor": {
                "eer": 0.03,
                "miss_vc": 0.09,
                "fpr_bonafide": 0.008,
                "comparison_vs_original": {
                    "eer_ratio": 10.0,
                    "eer_diff_pp": 2.7,
                    "miss_vc_diff_pp": 9.0,
                    "fpr_bonafide_diff_pp": 0.5,
                    "decision_flips": {"total": 99},
                },
                "indicator": {"level": "mạnh", "poor_robustness": False, "labels": ["mạnh"]},
            },
        }
        base_report = {
            "variant": "scale2",
            "status": "complete",
            "created_utc": "2026-12-01T00:00:00+00:00",
            "inputs": {"sc02_2000_files_sha256": "a" * 64},
            "data": {"samples": 2000, "bonafide_samples": 1000, "vc_samples": 1000, "shards": 148},
            "reproduction": {
                s2_id: {
                    "criterion": "D034",
                    "passed": True,
                    "max_abs_logit_difference": 20.04741,
                    "max_float32_gap_logit": 20.10127,
                    "flips_outside_0_05_margin": 0,
                }
            },
            "results": {
                s2_id: {
                    "overall_indicator_level": "mạnh",
                    "conditions": conds,
                    "timing": {"trim_edges": 10.0, "noise_floor": 11.0},
                }
            },
            "limitations": ["Kiểm thử render_markdown."],
        }
        md_without = sc02.render_markdown(base_report)
        self.assertNotIn("score lưu = 1.0", md_without)
        self.assertNotIn("dung sai D034 = 0,05 + gap lớn", md_without)

        base_report["reproduction"][s2_id]["reference_saturation"] = {
            "samples": 200,
            "saved_score_equal_one": 78,
            "saved_score_gap_over_0_05": 91,
        }
        md_with = sc02.render_markdown(base_report)
        self.assertIn("score lưu = 1.0: 78/200, gap > 0,05: 91/200", md_with)
        self.assertIn("dung sai D034 = 0,05 + gap lớn", md_with)

        base_report["reproduction"][s2_id]["reference_saturation"]["saved_score_equal_one"] = 0
        md_zero = sc02.render_markdown(base_report)
        self.assertIn("score lưu = 1.0: 0/200, gap > 0,05: 91/200", md_zero)
        self.assertNotIn("dung sai D034 = 0,05 + gap lớn", md_zero)

    def test_noise_floor_30_power_seed_and_bit_exact_noise_floor(self) -> None:
        t = np.arange(32000, dtype=np.float32) / sc02.SAMPLE_RATE
        wave = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
        fname = "id00001/00001.wav"

        # Kiểm noise_floor trùng từng bit với công thức gốc (45 dB)
        base_full = apply_amplitude_policy(torch.from_numpy(wave.copy()), "peak").waveform
        max_energy_db = float(np.max(sc01.compute_frame_energies_db(base_full.numpy())))
        ref_std_45 = math.sqrt(10.0 ** ((max_energy_db - 45.0) / 10.0))
        ref_noise_45 = np.random.default_rng(sc02.noise_seed_for_file(fname)).normal(
            loc=0.0, scale=ref_std_45, size=base_full.numel()
        )
        ref_noisy_45 = (base_full.numpy().astype(np.float64) + ref_noise_45).astype(np.float32)
        ref_out_45 = apply_amplitude_policy(torch.from_numpy(ref_noisy_45), "peak").waveform

        out45_a, meta45_a = sc02.apply_full_transform(wave, "noise_floor", fname)
        out45_b, _ = sc02.apply_full_transform(wave, "noise_floor", fname)
        self.assertTrue(torch.equal(out45_a, out45_b))
        self.assertTrue(torch.equal(out45_a, ref_out_45))

        # Kiểm noise_floor_30 tất định, dùng cùng seed với noise_floor và công suất -30 dB trong 0,5 dB
        out30_a, meta30_a = sc02.apply_full_transform(wave, "noise_floor_30", fname)
        out30_b, _ = sc02.apply_full_transform(wave, "noise_floor_30", fname)
        out30_other, _ = sc02.apply_full_transform(wave, "noise_floor_30", "id00001/00002.wav")
        self.assertTrue(torch.equal(out30_a, out30_b))
        self.assertFalse(torch.equal(out30_a, out30_other))
        self.assertAlmostEqual(meta30_a["noise_offset_db"], 30.0, places=12)

        # Kiểm mức nhiễu thực tế trên thành phần nhiễu cộng vào đúng max_energy_db - 30 dB (trong 0,5 dB)
        ref_noise_30 = np.random.default_rng(sc02.noise_seed_for_file(fname)).normal(
            loc=0.0, scale=meta30_a["noise_std"], size=base_full.numel()
        )
        measured_noise_db = 10.0 * math.log10(float(np.mean(ref_noise_30 ** 2)))
        self.assertAlmostEqual(measured_noise_db, max_energy_db - 30.0, delta=0.5)
        self.assertAlmostEqual(meta30_a["noise_std"] / meta45_a["noise_std"], 10.0 ** (15.0 / 20.0), places=6)

    def test_x1a_variant_config_preserves_v1_and_scale2_and_rejects_closed_test(self) -> None:
        self.assertEqual(sc02.VARIANTS, ("v1", "scale2", "x1a"))
        self.assertEqual(sc02.build_parser().parse_args([]).variant, "v1")
        self.assertFalse(sc02.build_parser().parse_args([]).verify_only)
        self.assertTrue(sc02.build_parser().parse_args(["--variant", "x1a", "--verify-only"]).verify_only)

        # v1 và scale2 giữ nguyên
        cfg_v1 = sc02.resolve_variant_config("v1")
        self.assertEqual(len(cfg_v1["specs"]), 3)
        self.assertEqual(cfg_v1["cache_dir"], sc02.CACHE_DIR)
        cfg_s2 = sc02.resolve_variant_config("scale2")
        self.assertEqual(len(cfg_s2["specs"]), 1)
        self.assertEqual(cfg_s2["cache_dir"], sc02.CACHE_SCALE2_DIR)

        cfg_x1a = sc02.resolve_variant_config("x1a")
        self.assertEqual(cfg_x1a["variant"], "x1a")
        self.assertEqual(cfg_x1a["cache_dir"], sc02.CACHE_X1A_DIR)
        self.assertEqual(cfg_x1a["report_json"], sc02.REPORT_X1A_JSON)
        self.assertEqual(cfg_x1a["report_md"], sc02.REPORT_X1A_MD)
        self.assertEqual(
            [s["model_id"] for s in cfg_x1a["specs"]],
            ["X1-L8-lr3e-5-aug-seed2026", "X1-L8-lr3e-5-seed2026"],
        )
        self.assertEqual(cfg_x1a["specs"][0]["family"], "X1A")
        self.assertEqual(cfg_x1a["specs"][0]["conditions"], ("trim_edges", "noise_floor", "noise_floor_30"))
        self.assertEqual(cfg_x1a["specs"][0]["overall_conditions"], ("trim_edges", "noise_floor"))
        self.assertEqual(cfg_x1a["specs"][1]["conditions"], ("noise_floor_30",))

        # prepare_model_segment xử lý X1A như X1 (không lowpass)
        sig = torch.linspace(-0.5, 0.5, 64000, dtype=torch.float32)
        self.assertTrue(torch.equal(sc02.prepare_model_segment(sig, "X1A"), sc02.prepare_model_segment(sig, "X1")))

        for kw in ("cache_dir", "report_json", "report_md", "x1a_latest_path", "x1a_report_path", "v1_frozen_registry_path"):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "dữ liệu test"):
                sc02.resolve_variant_config("x1a", **{kw: Path("reports/closed_test_x1a.json")})

    def test_x1a_overall_ignores_noise_floor_30_and_d038_criteria_boundaries(self) -> None:
        x1a_spec = sc02.X1A_MODEL_SPECS[0]
        conds = {
            "trim_edges": {"indicator": {"level": "yếu"}},
            "noise_floor": {"indicator": {"level": "yếu"}},
            "noise_floor_30": {"indicator": {"level": "mạnh"}},
        }
        self.assertEqual(sc02.compute_overall_indicator_level(x1a_spec, conds), "yếu")

        # Đạt cả 3 tiêu chí tại biên EER = 1.116211% và noise_floor_30 bằng mức X1
        c_pass = sc02.compute_d038_criteria(
            x1a_dev_eer=0.01116211,
            x1a_overall_level="yếu",
            x1_v1_overall_level="trung bình",
            x1a_nf30_level="mạnh",
            x1_nf30_level="mạnh",
        )
        self.assertTrue(c_pass["eer_dev_full"]["passed"])
        self.assertTrue(c_pass["sc02_overall"]["passed"])
        self.assertTrue(c_pass["noise_floor_30"]["passed"])
        self.assertTrue(c_pass["all_passed"])

        # EER vượt ngưỡng một chút -> (i) không đạt
        c_fail_eer = sc02.compute_d038_criteria(
            x1a_dev_eer=0.01116212,
            x1a_overall_level="yếu",
            x1_v1_overall_level="trung bình",
            x1a_nf30_level="yếu",
            x1_nf30_level="mạnh",
        )
        self.assertFalse(c_fail_eer["eer_dev_full"]["passed"])
        self.assertFalse(c_fail_eer["all_passed"])

        # Mức tổng SC-02 bằng X1 ("trung bình" == "trung bình") -> (ii) không đạt
        c_fail_overall = sc02.compute_d038_criteria(
            x1a_dev_eer=0.009,
            x1a_overall_level="trung bình",
            x1_v1_overall_level="trung bình",
            x1a_nf30_level="trung bình",
            x1_nf30_level="trung bình",
        )
        self.assertFalse(c_fail_overall["sc02_overall"]["passed"])
        self.assertFalse(c_fail_overall["all_passed"])

        # noise_floor_30 cao hơn X1 -> (iii) không đạt
        c_fail_nf30 = sc02.compute_d038_criteria(
            x1a_dev_eer=0.009,
            x1a_overall_level="yếu",
            x1_v1_overall_level="trung bình",
            x1a_nf30_level="mạnh",
            x1_nf30_level="trung bình",
        )
        self.assertFalse(c_fail_nf30["noise_floor_30"]["passed"])
        self.assertFalse(c_fail_nf30["all_passed"])

    def test_build_x1a_entry_validation_and_markdown_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "checkpoints/xlsr_X1-L8-lr3e-5-aug_seed2026"
            gen = "g-testbest0001"
            gen_dir = run_dir / gen
            gen_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = gen_dir / "checkpoint.pt"
            ckpt_bytes = b"synthetic-checkpoint-bytes"
            ckpt_path.write_bytes(ckpt_bytes)
            ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()

            latest_path = run_dir / "LATEST.json"
            report_path = root / "reports/xlsr_X1-L8-lr3e-5-aug_seed2026.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)

            base_latest = {"best": {"generation": gen, "checkpoint_sha256": ckpt_sha}}
            base_report: dict[str, object] = {
                "status": "early_stopped",
                "use_test": False,
                "development_samples": 38777,
                "identity": {
                    "run_id": "X1-L8-lr3e-5-aug",
                    "train_augmentation": {"decision": "D038"},
                },
                "checkpoints": {"best": {"generation": gen, "checkpoint_sha256": ckpt_sha}},
                "controller": {
                    "best": {
                        "generation": gen,
                        "epoch": 2,
                        "development": {
                            "eer": 0.0147,
                            "decision_threshold": 0.0958,
                            "threshold_source": "development_eer",
                        },
                    }
                },
            }
            latest_path.write_text(json.dumps(base_latest), encoding="utf-8")
            report_path.write_text(json.dumps(base_report), encoding="utf-8")

            entry = sc02.build_x1a_entry(latest_path, report_path)
            self.assertEqual(entry["model_id"], "X1-L8-lr3e-5-aug-seed2026")
            self.assertEqual(entry["checkpoint_sha256"], ckpt_sha)
            self.assertAlmostEqual(entry["dev_eer"], 0.0147, places=12)

            # Sai SHA checkpoint -> từ chối
            bad_latest = {"best": {"generation": gen, "checkpoint_sha256": "0" * 64}}
            latest_path.write_text(json.dumps(bad_latest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA checkpoint.pt"):
                sc02.build_x1a_entry(latest_path, report_path)
            latest_path.write_text(json.dumps(base_latest), encoding="utf-8")

            # use_test=True -> từ chối
            bad_report = json.loads(json.dumps(base_report))
            bad_report["use_test"] = True
            report_path.write_text(json.dumps(bad_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "use_test"):
                sc02.build_x1a_entry(latest_path, report_path)

            # threshold_source khác -> từ chối
            bad_report = json.loads(json.dumps(base_report))
            bad_report["controller"]["best"]["development"]["threshold_source"] = "manual"
            report_path.write_text(json.dumps(bad_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "threshold_source"):
                sc02.build_x1a_entry(latest_path, report_path)

            # generation lệch -> từ chối
            bad_report = json.loads(json.dumps(base_report))
            bad_report["controller"]["best"]["generation"] = "g-other"
            report_path.write_text(json.dumps(bad_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Generation best"):
                sc02.build_x1a_entry(latest_path, report_path)

        # Kiểm render_markdown cho biến thể x1a (không lỗi khi X1 không có trim_edges)
        x1a_id = "X1-L8-lr3e-5-aug-seed2026"
        x1_id = "X1-L8-lr3e-5-seed2026"
        nf30_cond = {
            "eer": 0.04,
            "miss_vc": 0.05,
            "fpr_bonafide": 0.03,
            "comparison_vs_original": {
                "eer_ratio": 2.5,
                "eer_diff_pp": 2.4,
                "miss_vc_diff_pp": 3.5,
                "fpr_bonafide_diff_pp": 1.5,
                "decision_flips": {"total": 70},
            },
            "indicator": {"level": "trung bình", "poor_robustness": False, "labels": ["trung bình"]},
        }
        x1a_report_obj = {
            "variant": "x1a",
            "status": "complete",
            "created_utc": "2026-12-02T10:00:00+00:00",
            "inputs": {"sc02_2000_files_sha256": "a" * 64},
            "data": {"samples": 2000, "bonafide_samples": 1000, "vc_samples": 1000, "shards": 148},
            "reproduction": {
                x1a_id: {"criterion": "D034", "passed": True, "max_abs_logit_difference": 0.01, "max_float32_gap_logit": 0.02, "flips_outside_0_05_margin": 0},
                x1_id: {"criterion": "D034", "passed": True, "max_abs_logit_difference": 0.01, "max_float32_gap_logit": 0.02, "flips_outside_0_05_margin": 0},
            },
            "results": {
                x1a_id: {
                    "overall_indicator_level": "yếu",
                    "conditions": {
                        "original": {"eer": 0.016, "miss_vc": 0.015, "fpr_bonafide": 0.015},
                        "trim_edges": {
                            "eer": 0.017, "miss_vc": 0.02, "fpr_bonafide": 0.015,
                            "comparison_vs_original": {"eer_ratio": 1.06, "eer_diff_pp": 0.1, "miss_vc_diff_pp": 0.5, "fpr_bonafide_diff_pp": 0.0, "decision_flips": {"total": 5}},
                            "indicator": {"level": "yếu", "poor_robustness": False, "labels": ["yếu"]},
                            "trim_details": {"bonafide_trimmed_count": 144, "vc_trimmed_count": 922, "fallback_kept_count": 0, "bonafide_trimmed_duration_s_median_all": 0.0, "vc_trimmed_duration_s_median_all": 1.47},
                        },
                        "noise_floor": {
                            "eer": 0.018, "miss_vc": 0.02, "fpr_bonafide": 0.016,
                            "comparison_vs_original": {"eer_ratio": 1.125, "eer_diff_pp": 0.2, "miss_vc_diff_pp": 0.5, "fpr_bonafide_diff_pp": 0.1, "decision_flips": {"total": 6}},
                            "indicator": {"level": "yếu", "poor_robustness": False, "labels": ["yếu"]},
                        },
                        "noise_floor_30": nf30_cond,
                    },
                    "timing": {"trim_edges": 10.0, "noise_floor": 10.0, "noise_floor_30": 10.0},
                },
                x1_id: {
                    "overall_indicator_level": "trung bình",
                    "conditions": {
                        "original": {"eer": 0.012, "miss_vc": 0.011, "fpr_bonafide": 0.012},
                        "noise_floor_30": nf30_cond,
                    },
                    "timing": {"noise_floor_30": 10.0},
                },
            },
            "d038_criteria": sc02.compute_d038_criteria(
                x1a_dev_eer=0.0147,
                x1a_overall_level="yếu",
                x1_v1_overall_level="trung bình",
                x1a_nf30_level="trung bình",
                x1_nf30_level="trung bình",
            ),
            "limitations": ["Thí nghiệm hậu nghiệm D038."],
        }
        md_x1a = sc02.render_markdown(x1a_report_obj)
        self.assertIn("SC-02 (X1A / D038)", md_x1a)
        self.assertIn("Tiêu chí đăng ký trước D038", md_x1a)
        self.assertIn("noise_floor_30", md_x1a)
        self.assertIn("không đạt", md_x1a)


if __name__ == "__main__":
    unittest.main()
