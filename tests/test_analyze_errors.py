"""Kiểm thử scripts/analyze_errors.py bằng dữ liệu tổng hợp nhỏ."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from typing import Any

import numpy as np

from scripts import analyze_errors as ae
from scripts import probe_shortcut_sc02 as sc02


def _make_registry(entries: list[dict[str, Any]], path: Path) -> None:
    path.write_text(
        json.dumps({"complete": True, "decision": "D032", "entries": entries}),
        encoding="utf-8",
    )


def _make_score_file(
    path: Path,
    *,
    model_id: str,
    condition: str,
    checkpoint_sha: str,
    records: list[dict[str, Any]],
    complete: bool = True,
    samples: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "complete": complete,
        "split": "test",
        "model_id": model_id,
        "condition": condition,
        "checkpoint_sha256": checkpoint_sha,
        "samples": len(records) if samples is None else samples,
        "records": records,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class AnalyzeErrorsTests(unittest.TestCase):
    def test_utt_type_and_speaker_error_rates_match_hand_calculation(self) -> None:
        # 10 người nói (S0..S9), 20 mẫu (2 mẫu mỗi người nói), threshold = 0.5:
        # S0: 2 bonafide (score 0.8, 0.9) -> 2 lỗi FP
        # S1: 2 VC (score 0.1, 0.2) -> 2 lỗi miss
        # S2: 1 bonafide (0.7 -> lỗi), 1 AP (0.1 -> lỗi) -> 2 lỗi
        # S3: 1 VC (0.3 -> lỗi), 1 replay (0.2 -> lỗi) -> 2 lỗi
        # S4..S9: mỗi người 2 mẫu đều đoán đúng (bonafide <0.5 hoặc spoof >=0.5) -> 0 lỗi
        speakers = [f"S{i // 2}" for i in range(20)]
        utt_types = [
            "bonafide", "bonafide",          # S0: 2/2 lỗi
            "voice_conversion", "voice_conversion",  # S1: 2/2 lỗi
            "bonafide", "adversarial_attack",        # S2: 2/2 lỗi
            "voice_conversion", "replay",            # S3: 2/2 lỗi
            "bonafide", "bonafide",          # S4: đúng
            "bonafide", "bonafide",          # S5: đúng
            "voice_conversion", "voice_conversion",  # S6: đúng
            "adversarial_attack", "adversarial_attack",  # S7: đúng
            "replay", "replay",              # S8: đúng
            "bonafide", "voice_conversion",  # S9: đúng
        ]
        labels = np.array([0 if u == "bonafide" else 1 for u in utt_types], dtype=np.int64)
        scores = np.array(
            [
                0.8, 0.9,  # S0 lỗi
                0.1, 0.2,  # S1 lỗi
                0.7, 0.1,  # S2 lỗi
                0.3, 0.2,  # S3 lỗi
                0.1, 0.2,  # S4 đúng
                0.3, 0.4,  # S5 đúng
                0.6, 0.7,  # S6 đúng
                0.8, 0.9,  # S7 đúng
                0.6, 0.7,  # S8 đúng
                0.2, 0.8,  # S9 đúng
            ],
            dtype=np.float64,
        )

        utt_res = ae.compute_utt_type_error_rates(labels, utt_types, scores, threshold=0.5)
        # bonafide: 8 mẫu, 3 lỗi (S0*2, S2*1) -> 3/8 = 0.375
        self.assertAlmostEqual(utt_res["overall_fpr"], 3.0 / 8.0, places=12)
        self.assertAlmostEqual(utt_res["by_utt_type"]["bonafide"]["error_rate"], 3.0 / 8.0, places=12)
        # VC: 6 mẫu, 3 lỗi (S1*2, S3*1) -> 3/6 = 0.5
        self.assertAlmostEqual(utt_res["by_utt_type"]["voice_conversion"]["error_rate"], 0.5, places=12)
        # AP: 3 mẫu, 1 lỗi (S2*1) -> 1/3
        self.assertAlmostEqual(utt_res["by_utt_type"]["adversarial_attack"]["error_rate"], 1.0 / 3.0, places=12)
        # Replay: 3 mẫu, 1 lỗi (S3*1) -> 1/3, đánh dấu descriptive_only
        self.assertAlmostEqual(utt_res["by_utt_type"]["replay"]["error_rate"], 1.0 / 3.0, places=12)
        self.assertTrue(utt_res["by_utt_type"]["replay"]["descriptive_only"])
        # Spoof chung: 12 mẫu, 5 lỗi -> 5/12
        self.assertAlmostEqual(utt_res["overall_fnr"], 5.0 / 12.0, places=12)

        err_mask = ae.compute_error_mask(labels, scores, threshold=0.5)
        spk_res = ae.compute_speaker_error_stats(speakers, utt_types, err_mask)
        self.assertEqual(spk_res["total_speakers"], 10)
        self.assertEqual(spk_res["total_errors"], 8)
        self.assertEqual(spk_res["speakers_with_errors"], 4)
        # 10% của 10 người nói = 1 người nói đầu (S0 có 2/8 lỗi = 0.25)
        self.assertEqual(spk_res["top_10pct_speaker_count"], 1)
        self.assertEqual(spk_res["top_10pct_errors"], 2)
        self.assertAlmostEqual(spk_res["top_10pct_error_share"], 0.25, places=12)
        self.assertEqual(spk_res["top_10_speakers"][0]["speaker_id"], "S0")
        self.assertEqual(spk_res["top_10_speakers"][0]["by_utt_type"]["bonafide"]["errors"], 2)
        self.assertEqual(spk_res["top_10_speakers"][2]["speaker_id"], "S2")
        self.assertEqual(spk_res["top_10_speakers"][2]["by_utt_type"]["adversarial_attack"]["errors"], 1)

    def test_seed_stability_and_system_overlap_jaccard(self) -> None:
        utt_types = ["bonafide", "bonafide", "voice_conversion", "voice_conversion", "adversarial_attack", "replay"]
        masks_x1 = {
            2026: np.array([True, False, True, False, False, False]),   # {0, 2}
            2027: np.array([False, True, True, False, False, False]),   # {1, 2}
            2028: np.array([False, False, True, True, False, False]),   # {2, 3}
        }
        # Mẫu 0, 1, 3 sai 1/3 seed; mẫu 2 sai 3/3 seed; mẫu 4, 5 đúng 3/3 seed.
        stab, set_x1 = ae.compute_seed_stability(utt_types, masks_x1)
        self.assertEqual(stab["0_of_3"], 2)
        self.assertEqual(stab["1_of_3"], 3)
        self.assertEqual(stab["2_of_3"], 0)
        self.assertEqual(stab["3_of_3"], 1)
        self.assertEqual(stab["at_least_1_of_3"], 4)
        self.assertEqual(set_x1, {2})
        self.assertEqual(stab["by_utt_type"]["voice_conversion"]["3_of_3"], 1)
        self.assertEqual(stab["by_utt_type"]["voice_conversion"]["1_of_3"], 1)

        # Chồng lấn giữa X1={2, 4} và B0-v2={2, 3, 5}: giao={2}, hợp={2,3,4,5} -> Jaccard=1/4=0.25, X1 trong B0=1/2=0.5
        overlap = ae.compute_system_overlap({"B0-v2": {2, 3, 5}, "X1": {2, 4}})
        self.assertEqual(overlap["pairwise"]["X1"]["B0-v2"]["intersection"], 1)
        self.assertEqual(overlap["pairwise"]["X1"]["B0-v2"]["union"], 4)
        self.assertAlmostEqual(overlap["pairwise"]["X1"]["B0-v2"]["jaccard"], 0.25, places=12)
        self.assertAlmostEqual(overlap["highlights"]["x1_in_b0_v2"]["fraction_x1_in_b0"], 0.5, places=12)

    def test_audio_features_synthetic_half_second_silence_and_sine(self) -> None:
        sr = 16_000
        silence_half = np.zeros(8_000, dtype=np.float32)  # 0.5 s
        t = np.arange(16_000, dtype=np.float64) / sr
        sine_one = (0.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)  # 1.0 s
        waveform = np.concatenate([silence_half, sine_one, silence_half])  # 2.0 s = 32.000 mẫu

        feats = ae.compute_audio_features_for_waveform(waveform, sample_rate=sr)
        _, trim_meta = sc02.apply_full_transform(waveform, "trim_edges", "synthetic.wav")
        expected_edge_silence_s = trim_meta["trimmed_samples"] / sr

        self.assertAlmostEqual(feats["duration_s"], 2.0, places=12)
        self.assertAlmostEqual(feats["edge_silence_s"], expected_edge_silence_s, places=12)
        # Sóng sin 1s có lặng ~0.5s mỗi đầu (chênh lệch <= 25 ms do khung 400 mẫu ở biên)
        self.assertGreater(feats["edge_silence_s"], 0.94)
        self.assertLessEqual(feats["edge_silence_s"], 1.0)
        self.assertAlmostEqual(feats["silence_ratio"], feats["edge_silence_s"] / 2.0, places=12)
        # Hơn 10% khung là lặng tuyệt đối (-120 dB) và max khung của sine (sau peak 0.95) khoảng -3.46 dB
        self.assertLess(feats["noise_floor_db"], -100.0)
        self.assertTrue(all(math.isfinite(v) for v in feats.values()))

    def test_reject_closed_test_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "closed_test"):
            ae.reject_test_path(Path("data/processed/packed/closed_test_full_v1"))
        with self.assertRaisesRegex(ValueError, "closed_test"):
            ae.reject_test_path(Path("data/manifests/CLOSED_TEST_full_v1.csv"))
        with self.assertRaisesRegex(ValueError, "closed_test"):
            ae.run_error_analysis(dev_artifact_dir=Path("data/processed/packed/closed_test_full_v1"))

    def test_load_test_scores_stops_on_incomplete_or_wrong_sample_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path = root / "reg.json"
            ckpt_sha = "a" * 64
            _make_registry(
                [
                    {
                        "model_id": "X1-L8-lr3e-5-seed2026",
                        "family": "X1",
                        "training_seed": 2026,
                        "checkpoint_sha256": ckpt_sha,
                        "decision_threshold": 0.5,
                        "status": "present",
                    }
                ],
                reg_path,
            )
            reg_by_id, _ = ae.load_registries([reg_path])
            records = [
                {
                    "file": f"f{i}.wav",
                    "label": i % 2,
                    "raw_logit": 0.0,
                    "score": 0.4,
                    "speaker_id": f"S{i}",
                    "utt_type": "bonafide" if i % 2 == 0 else "voice_conversion",
                }
                for i in range(4)
            ]

            # Trường hợp 1: samples khác 30698 (mặc định của bước 1)
            score_dir_1 = root / "scores_wrong_samples"
            _make_score_file(
                score_dir_1 / "p1/test__X1-L8-lr3e-5-seed2026__original.json",
                model_id="X1-L8-lr3e-5-seed2026",
                condition="original",
                checkpoint_sha=ckpt_sha,
                records=records,
                complete=True,
            )
            with self.assertRaisesRegex(ValueError, "30698"):
                ae.load_and_validate_test_scores(score_dir_1, reg_by_id, expected_runs=1)

            # Trường hợp 2: complete == False
            score_dir_2 = root / "scores_incomplete"
            _make_score_file(
                score_dir_2 / "p1/test__X1-L8-lr3e-5-seed2026__original.json",
                model_id="X1-L8-lr3e-5-seed2026",
                condition="original",
                checkpoint_sha=ckpt_sha,
                records=records,
                complete=False,
            )
            with self.assertRaisesRegex(ValueError, "complete != true"):
                ae.load_and_validate_test_scores(score_dir_2, reg_by_id, expected_samples=4, expected_runs=1)

            # Trường hợp 3: lệch danh sách file giữa 2 file score
            score_dir_3 = root / "scores_mismatch_files"
            _make_score_file(
                score_dir_3 / "p1/test__X1-L8-lr3e-5-seed2026__original.json",
                model_id="X1-L8-lr3e-5-seed2026",
                condition="original",
                checkpoint_sha=ckpt_sha,
                records=records,
                complete=True,
            )
            records_diff = [dict(r) for r in records]
            records_diff[0]["file"] = "other.wav"
            _make_score_file(
                score_dir_3 / "p1/test__X1-L8-lr3e-5-seed2026__lowpass_7k.json",
                model_id="X1-L8-lr3e-5-seed2026",
                condition="lowpass_7k",
                checkpoint_sha=ckpt_sha,
                records=records_diff,
                complete=True,
            )
            with self.assertRaisesRegex(ValueError, "lệch với lượt tham chiếu"):
                ae.load_and_validate_test_scores(score_dir_3, reg_by_id, expected_samples=4, expected_runs=2)

    def test_t2_flips_t1f_quantiles_and_d2_quartiles_with_ties(self) -> None:
        utt_types = ["bonafide", "bonafide", "voice_conversion", "adversarial_attack", "replay"]
        orig_scores = np.array([0.2, 0.8, 0.9, 0.3, 0.7], dtype=np.float64)
        cond_scores = np.array([0.7, 0.3, 0.2, 0.8, 0.6], dtype=np.float64)
        flips = ae.compute_decision_flips(utt_types, orig_scores, cond_scores, threshold=0.5)
        self.assertEqual(flips["total_flips"], 4)
        self.assertEqual(flips["bonafide_to_spoof"], 2)  # idx 0 (bonafide), idx 3 (AP)
        self.assertEqual(flips["spoof_to_bonafide"], 2)  # idx 1 (bonafide), idx 2 (VC)
        self.assertEqual(flips["by_utt_type"]["bonafide"]["bonafide_to_spoof"], 1)
        self.assertEqual(flips["by_utt_type"]["bonafide"]["spoof_to_bonafide"], 1)
        self.assertEqual(flips["by_utt_type"]["voice_conversion"]["spoof_to_bonafide"], 1)
        self.assertEqual(flips["by_utt_type"]["adversarial_attack"]["bonafide_to_spoof"], 1)
        self.assertEqual(flips["by_utt_type"]["replay"]["total_flips"], 0)

        # T1f raw_logit quantiles
        runs = [
            {"raw_logits": np.array([-2.0, -1.0, 1.0, 2.0, 3.0])},
            {"raw_logits": np.array([-4.0, -3.0, 3.0, 4.0, 5.0])},
            {"raw_logits": np.array([-6.0, -5.0, 5.0, 6.0, 7.0])},
        ]
        q_res = ae.compute_raw_logit_quantiles(runs, utt_types)
        # bonafide pooled: [-6, -5, -4, -3, -2, -1] -> median = -3.5
        self.assertEqual(q_res["bonafide"]["count_pooled"], 6)
        self.assertAlmostEqual(q_res["bonafide"]["quantiles"]["p50"], -3.5, places=12)

        # D2 quartiles với nhiều giá trị trùng tại 0 (9 giá trị 0.0 và 1 giá trị 2.0 -> p25=p50=p75=0.0)
        vals = np.array([0.0] * 9 + [2.0], dtype=np.float64)
        errs = np.array([False] * 8 + [True, True], dtype=bool)
        q_ties = ae.compute_quartile_error_rates(vals, errs)
        self.assertEqual(q_ties["bins"][0]["count"], 9)
        self.assertAlmostEqual(q_ties["bins"][0]["error_rate"], 1.0 / 9.0, places=12)
        self.assertEqual(q_ties["bins"][1]["count"], 0)
        self.assertIsNone(q_ties["bins"][1]["error_rate"])
        self.assertEqual(q_ties["bins"][2]["count"], 0)
        self.assertEqual(q_ties["bins"][3]["count"], 1)
        self.assertAlmostEqual(q_ties["bins"][3]["error_rate"], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
