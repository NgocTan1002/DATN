"""D038 (X1A): kiểm thử tăng cường khoảng lặng/nhiễu trước crop, packed hook và identity XLS-R."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from scripts import train_xlsr as runner
from scripts.train_b0 import _set_seed
from src.data import augment_x1a, lowpass
from src.data.amplitude import apply_amplitude_policy
from src.data.packed import PackedManifestDataset
from src.training.full_training import GenerationStore
from tests import test_xlsr_runner as runner_tests
from tests.test_b0_v2_runner import _write_artifact

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
X1A = "X1-L8-lr3e-5-aug"
X1R = "X1-L8-lr3e-5-lp7k"
IDENTITY_EXCLUDED_KEYS = ("source_files", "source_tree_sha256")


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")


class CaptureIdentity(Exception):
    pass


class AugmentX1ATests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_x1a_determinism_by_seed_epoch_and_source_index(self) -> None:
        t = torch.arange(48_000, dtype=torch.float32) / 16_000.0
        wave = apply_amplitude_policy(0.8 * torch.sin(2.0 * math.pi * 440.0 * t), "peak").waveform

        # Tìm một source_index mà epoch 0 và epoch 1 khác nhau ở quyết định hoặc giá trị.
        found_diff = False
        for src_idx in range(20):
            out0_a, meta0_a = augment_x1a.apply_x1a(wave, augment_x1a.x1a_rng(2026, 0, src_idx))
            out0_b, meta0_b = augment_x1a.apply_x1a(wave, augment_x1a.x1a_rng(2026, 0, src_idx))
            self.assertTrue(torch.equal(out0_a, out0_b))
            self.assertEqual(meta0_a, meta0_b)

            out1, meta1 = augment_x1a.apply_x1a(wave, augment_x1a.x1a_rng(2026, 1, src_idx))
            if not torch.equal(out0_a, out1) or meta0_a != meta1:
                found_diff = True
        self.assertTrue(found_diff)

        # Kiểm định seed X1A khác crop seed của PackedManifestDataset.
        crop_material = f"{2026}:{0}:{0}".encode("ascii")
        crop_seed = int.from_bytes(hashlib.sha256(crop_material).digest()[:8], "big")
        x1a_material = f"x1a:{2026}:{0}:{0}".encode("ascii")
        x1a_seed = int.from_bytes(hashlib.sha256(x1a_material).digest()[:8], "big")
        self.assertNotEqual(crop_seed, x1a_seed)

    def test_x1a_probabilities_and_parameter_ranges_over_4000_draws(self) -> None:
        t = torch.arange(16_000, dtype=torch.float32) / 16_000.0
        wave = apply_amplitude_policy(torch.sin(2.0 * math.pi * 1000.0 * t), "peak").waveform
        trim_count = 0
        noise_count = 0
        draws = 4000
        for idx in range(draws):
            _, meta = augment_x1a.apply_x1a(wave, augment_x1a.x1a_rng(2026, 0, idx))
            if meta["applied_trim"]:
                trim_count += 1
            if meta["applied_noise"]:
                noise_count += 1
            self.assertGreaterEqual(meta["trim_db"], 30.0)
            self.assertLessEqual(meta["trim_db"], 50.0)
            self.assertGreaterEqual(meta["noise_db"], 40.0)
            self.assertLessEqual(meta["noise_db"], 60.0)
        trim_rate = trim_count / draws
        noise_rate = noise_count / draws
        self.assertGreaterEqual(trim_rate, 0.46)
        self.assertLessEqual(trim_rate, 0.54)
        self.assertGreaterEqual(noise_rate, 0.46)
        self.assertLessEqual(noise_rate, 0.54)

    def test_x1a_trim_cuts_leading_and_trailing_silence_and_keeps_all_silent(self) -> None:
        t = torch.arange(32_000, dtype=torch.float32) / 16_000.0
        mid = 0.9 * torch.sin(2.0 * math.pi * 1000.0 * t)
        wave = torch.cat([torch.zeros(8_000), mid, torch.zeros(8_000)]).to(torch.float32)
        wave = apply_amplitude_policy(wave, "peak").waveform

        checked_trim = False
        for idx in range(50):
            out, meta = augment_x1a.apply_x1a(wave, augment_x1a.x1a_rng(2026, 0, idx))
            if meta["applied_trim"] and not meta["applied_noise"]:
                self.assertGreater(meta["trimmed_samples"], 14_000)
                self.assertLess(out.numel(), 34_000)
                checked_trim = True
                break
        self.assertTrue(checked_trim)

        silent = torch.zeros(16_000, dtype=torch.float32)
        for idx in range(20):
            out_s, meta_s = augment_x1a.apply_x1a(silent, augment_x1a.x1a_rng(2026, 0, idx))
            self.assertFalse(meta_s["applied_trim"])
            self.assertEqual(meta_s["trimmed_samples"], 0)
            self.assertEqual(out_s.numel(), 16_000)

    def test_x1a_noise_power_matches_target_snr_within_0_5_db(self) -> None:
        t = torch.arange(64_000, dtype=torch.float32) / 16_000.0
        wave = apply_amplitude_policy(torch.sin(2.0 * math.pi * 1000.0 * t), "peak").waveform
        max_frame_db = float(np.max(augment_x1a.frame_energy_db(wave)))

        verified = False
        for idx in range(50):
            out, meta = augment_x1a.apply_x1a(wave, augment_x1a.x1a_rng(2026, 0, idx))
            if not meta["applied_trim"] and meta["applied_noise"]:
                diff = (out - wave).numpy().astype(np.float64)
                measured_db = 10.0 * math.log10(float(np.mean(diff * diff)))
                expected_db = max_frame_db - float(meta["noise_db"])
                self.assertLessEqual(abs(measured_db - expected_db), 0.5)
                verified = True
                break
        self.assertTrue(verified)


class X1APackedAndRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.plan = json.loads((ROOT / "configs/xlsr_training.json").read_text(encoding="utf-8"))
        self.train, self.dev = self.root / "train", self.root / "dev"
        _write_artifact(self.train, split="closed_train", rows=4, manifest_sha256="a" * 64, offset=3)
        _write_artifact(self.dev, split="closed_dev", rows=4, manifest_sha256="b" * 64, offset=6)
        self.fixture_plan = copy.deepcopy(self.plan)
        self.fixture_plan["implementation"]["ready_for_training"] = True
        for prefix, path in (("train", self.train), ("development", self.dev)):
            metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            self.fixture_plan["data"][prefix + "_samples"] = 4
            self.fixture_plan["data"][prefix + "_metadata_sha256"] = runner.sha256(path / "metadata.json")
            self.fixture_plan["data"][prefix + "_manifest_sha256"] = metadata["source_manifest_sha256"]
            self.fixture_plan["data"][prefix + "_artifact_waveforms_sha256"] = metadata["waveforms_sha256"]
        self.plan_path = self.root / "plan.json"
        self.plan_path.write_text(json.dumps(self.fixture_plan), encoding="utf-8")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def backbone(self, *args: Any, **kwargs: Any) -> Wav2Vec2Model:
        _set_seed(2026)
        config = json.loads((ROOT / "configs/xlsr_smoke.json").read_text(encoding="utf-8"))["backbone"]
        config.update(num_hidden_layers=9, layerdrop=0.1, apply_spec_augment=True)
        return Wav2Vec2Model(Wav2Vec2Config(**config))

    def invoke(self, run_id: str, name: str, callback: Any, extra: list[str] | None = None) -> int:
        configuration = runner.validate_plan(self.plan, run_id, 2026)
        command = [
            "--plan", str(self.plan_path),
            "--run-id", run_id,
            "--training-seed", "2026",
            "--device", "cpu",
            "--pretrained-dir", str(self.root / "no-real-weights"),
            "--train-artifact", str(self.train),
            "--dev-artifact", str(self.dev),
            "--run-root", str(self.root / name),
            "--report-json", str(self.root / (name + ".json")),
        ]
        with (
            patch.object(runner, "validate_plan", return_value=configuration),
            patch.object(runner, "verify_pretrained", return_value={"fixture": "random"}),
            patch.object(runner, "load_xlsr_backbone", side_effect=self.backbone),
            patch.object(runner, "verify_packed_artifact"),
            patch.object(runner, "_sample_selection_sha256", return_value=self.plan["data"]["sample_selection_sha256"]),
            patch.object(runner, "run_training", side_effect=callback),
        ):
            return runner.main(command + (extra or []))

    def capture(self, run_id: str) -> dict[str, Any]:
        identities: list[dict[str, Any]] = []

        def observe(**kwargs: Any) -> dict[str, Any]:
            identities.append(copy.deepcopy(kwargs["identity"]))
            raise CaptureIdentity

        with self.assertRaises(CaptureIdentity):
            self.invoke(run_id, run_id, observe)
        return identities[0]

    def test_packed_pre_crop_transform_preserves_none_skips_eval_and_repeaks_train(self) -> None:
        # 1. pre_crop_transform=None giữ nguyên output bit-for-bit.
        ds_base = PackedManifestDataset(self.train, training=True, seed=2026, amplitude_policy="peak")
        ds_none = PackedManifestDataset(
            self.train, training=True, seed=2026, amplitude_policy="peak", pre_crop_transform=None
        )
        try:
            for epoch in (0, 2):
                ds_base.set_epoch(epoch)
                ds_none.set_epoch(epoch)
                for idx in range(len(ds_base)):
                    a, b = ds_base[idx], ds_none[idx]
                    self.assertEqual(a.keys(), b.keys())
                    self.assertTrue(torch.equal(a["waveform"], b["waveform"]))
        finally:
            ds_base.close()
            ds_none.close()

        # 2. training=False không bao giờ gọi pre_crop_transform.
        called: list[tuple[int, int]] = []

        def guard_transform(waveform: torch.Tensor, source_index: int, epoch: int) -> torch.Tensor:
            called.append((source_index, epoch))
            raise AssertionError("training=False không được gọi pre_crop_transform.")

        ds_eval = PackedManifestDataset(
            self.dev, training=False, seed=2026, amplitude_policy="peak", pre_crop_transform=guard_transform
        )
        try:
            item = ds_eval[0]
            self.assertEqual(item["waveform"].shape, (64_000,))
            self.assertEqual(called, [])
        finally:
            ds_eval.close()

        # 3. training=True với apply_x1a + re-peak cho 64.000 mẫu hữu hạn và peak = 0.95.
        def x1a_transform(waveform: torch.Tensor, source_index: int, epoch: int) -> torch.Tensor:
            out, _ = augment_x1a.apply_x1a(waveform, augment_x1a.x1a_rng(2026, epoch, source_index))
            return out

        ds_aug = PackedManifestDataset(
            self.train, training=True, seed=2026, amplitude_policy="peak", pre_crop_transform=x1a_transform
        )
        try:
            for epoch in range(3):
                ds_aug.set_epoch(epoch)
                for idx in range(len(ds_aug)):
                    item = ds_aug[idx]
                    w = item["waveform"]
                    self.assertEqual(w.shape, (64_000,))
                    self.assertTrue(bool(torch.isfinite(w).all()))
                    self.assertAlmostEqual(float(w.abs().max()), 0.95, places=5)
                    self.assertAlmostEqual(item["output_peak"], 0.95, places=5)
        finally:
            ds_aug.close()

    def test_x1_and_x1r_identities_unchanged_and_x1a_identity_registered(self) -> None:
        x1_identity = self.capture("X1-L8-lr3e-5")
        baseline = json.loads((FIXTURES / "t29_identity_X1-L8-lr3e-5_seed2026.json").read_text(encoding="utf-8"))
        diffs = sorted(k for k in set(x1_identity) | set(baseline) if x1_identity.get(k) != baseline.get(k))
        self.assertEqual(diffs, sorted(IDENTITY_EXCLUDED_KEYS))
        self.assertNotIn("train_augmentation", x1_identity)
        self.assertNotIn("input_condition", x1_identity)

        x1r_identity = self.capture(X1R)
        self.assertNotIn("train_augmentation", x1r_identity)
        self.assertEqual(
            x1r_identity["input_condition"],
            {
                "decision": "D035",
                "condition": "lowpass_7k",
                "base_run_id": "X1-L8-lr3e-5",
                "filter": lowpass.filter_parameters(),
                "implementation_sha256": runner.sha256(ROOT / "src/data/lowpass.py"),
            },
        )

        x1a_identity = self.capture(X1A)
        self.assertNotIn("input_condition", x1a_identity)
        self.assertEqual(x1a_identity["run_id"], X1A)
        self.assertEqual(x1a_identity["run"], runner.validate_plan(self.plan, "X1-L8-lr3e-5", 2026))
        self.assertEqual(
            x1a_identity["train_augmentation"],
            {
                "decision": "D038",
                "augmentation": "x1a",
                "base_run_id": "X1-L8-lr3e-5",
                **augment_x1a.x1a_identity(),
            },
        )
        # X1A phải khác X1 ở train_augmentation và run_id.
        self.assertNotEqual(x1a_identity["run_id"], x1_identity["run_id"])
        # Đảm bảo train_augmentation hoàn toàn roundtrip JSON.
        self.assertEqual(json.loads(json.dumps(x1a_identity["train_augmentation"])), x1a_identity["train_augmentation"])

    def test_x1a_cpu_train_only_augments_train_and_supports_exact_resume(self) -> None:
        real_run, real_aug = runner.run_training, augment_x1a.apply_x1a
        phase = ["outside"]
        calls: list[str] = []

        def tracked_aug(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
            calls.append(phase[0])
            return real_aug(*args, **kwargs)

        def shortened(**kwargs: Any) -> dict[str, Any]:
            kwargs.update(max_epochs=2, checkpoint_interval=1)
            step, evaluate = kwargs["train_step"], kwargs["evaluate"]

            def measured_step(*args: Any) -> float:
                phase[0] = "train"
                return step(*args)

            def measured_eval() -> dict[str, Any]:
                phase[0] = "eval"
                return evaluate()

            kwargs.update(train_step=measured_step, evaluate=measured_eval)
            return real_run(**kwargs)

        with patch.object(augment_x1a, "apply_x1a", side_effect=tracked_aug):
            self.assertEqual(self.invoke(X1A, "full", shortened), 0)
            self.assertEqual(self.invoke(X1A, "split", shortened, ["--session-steps", "1"]), 0)
            self.assertEqual(self.invoke(X1A, "split", shortened, ["--resume"]), 0)

        self.assertGreater(calls.count("train"), 0)
        self.assertEqual(calls.count("eval"), 0)
        full = GenerationStore(self.root / "full").load()
        resumed = GenerationStore(self.root / "split").load()
        self.assertEqual(full["identity"], resumed["identity"])
        runner_tests.RunnerTests.compare(self, {"payload": full}, {"payload": resumed})
        report = json.loads((self.root / "full.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "max_epochs")
        self.assertEqual(report["identity"]["run_id"], X1A)
        self.assertIn("train_augmentation", report["identity"])
        self.assertEqual(report["train_augmentation"], report["identity"]["train_augmentation"])


if __name__ == "__main__":
    unittest.main()
