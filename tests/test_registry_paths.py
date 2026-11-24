"""PREGATE-02-FIX: kiểm chuẩn hóa đường dẫn tương đối từ registry/cấp phép để chạy trên Linux/Colab."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import tempfile
import unittest

import torch

from scripts import build_model_registry as registry
from scripts import evaluate_full_split as evaluate
from src.models.lfcc_lcnn import build_lcnn_from_config

REGISTRY_FILES: tuple[str, ...] = (
    "reports/model_registry_v1.json",
    "reports/model_registry_x1r.json",
    "reports/model_registry_scale2.json",
)


class RegistryRelpathTests(unittest.TestCase):
    """Kiểm hàm registry_relpath và mô phỏng ghép PurePosixPath kiểu Linux trên 18 mục thật."""

    def test_backslash_and_slash_produce_identical_parts(self) -> None:
        win_path = r"kaggle_outputs\run_a\checkpoints\ckpt_1\g-abc\checkpoint.pt"
        posix_path = "kaggle_outputs/run_a/checkpoints/ckpt_1/g-abc/checkpoint.pt"
        win_rel = evaluate.registry_relpath(win_path)
        posix_rel = evaluate.registry_relpath(posix_path)
        self.assertIsInstance(win_rel, PurePosixPath)
        self.assertEqual(win_rel.parts, posix_rel.parts)
        self.assertEqual(
            win_rel.parts,
            ("kaggle_outputs", "run_a", "checkpoints", "ckpt_1", "g-abc", "checkpoint.pt"),
        )
        self.assertTrue(all("\\" not in part for part in win_rel.parts))

    def test_all_18_real_registry_checkpoints_and_source_reports(self) -> None:
        all_entries: list[dict[str, object]] = []
        for rel_path in REGISTRY_FILES:
            data = registry.load_json(evaluate.ROOT / rel_path)
            all_entries.extend(data["entries"])
        self.assertEqual(len(all_entries), 18)

        for entry in all_entries:
            checkpoint = str(entry["checkpoint"])
            source_report = str(entry["source_report"])
            with self.subTest(model_id=entry["model_id"]):
                ckpt_rel = evaluate.registry_relpath(checkpoint)
                report_rel = evaluate.registry_relpath(source_report)
                self.assertGreaterEqual(len(ckpt_rel.parts), 2)
                self.assertGreaterEqual(len(report_rel.parts), 2)
                self.assertTrue(all("\\" not in part for part in ckpt_rel.parts))
                self.assertTrue(all("\\" not in part for part in report_rel.parts))
                linux_ckpt = PurePosixPath("/content/ckpt").joinpath(*ckpt_rel.parts)
                self.assertEqual(str(linux_ckpt), "/content/ckpt/" + checkpoint.replace("\\", "/"))
                self.assertNotIn("\\", str(linux_ckpt))

    def test_rejects_invalid_paths(self) -> None:
        invalid_inputs = (
            "",
            "   ",
            "/abs/x",
            r"\abs\x",
            r"C:\x",
            "C:/x",
            "c:x",
            r"a\..\b",
            "../x",
            "..",
            ".",
        )
        for bad in invalid_inputs:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    evaluate.registry_relpath(bad)

    def test_linux_posix_simulation_with_real_x1_checkpoint(self) -> None:
        data = registry.load_json(evaluate.ROOT / "reports/model_registry_v1.json")
        entry = next(x for x in data["entries"] if x["model_id"] == "X1-L8-lr3e-5-seed2026")
        linux_joined = PurePosixPath("/content/ckpt").joinpath(*evaluate.registry_relpath(entry["checkpoint"]).parts)
        expected = (
            "/content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/"
            "checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/checkpoint.pt"
        )
        self.assertEqual(str(linux_joined), expected)


class BackslashFixtureEvaluationTests(unittest.TestCase):
    """Đảm bảo verify_permit và Models.load nạp đúng checkpoint khi registry dùng dấu \\."""

    def setUp(self) -> None:
        temp_base = evaluate.ROOT / ".cache/pregate02_fix/temp_tests"
        temp_base.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=temp_base)
        self.root = Path(self.directory.name)

        (self.root / "data/fake_dev_packed").mkdir(parents=True)
        (self.root / "data/fake_dev.csv").write_text("file,speaker_id,utt_type,binary_label,shard\n", encoding="utf-8")
        art = self.root / "data/fake_dev_packed"
        (art / "index.csv").write_bytes(b"index fixture")
        (art / "waveforms.f32").write_bytes(b"waveform fixture")
        manifest_sha = registry.sha256_file(self.root / "data/fake_dev.csv")
        (art / "metadata.json").write_text(
            json.dumps(
                {
                    "source_manifest_sha256": manifest_sha,
                    "index_sha256": registry.sha256_file(art / "index.csv"),
                    "waveforms_sha256": registry.sha256_file(art / "waveforms.f32"),
                }
            ),
            encoding="utf-8",
        )

        lcnn_cfg = registry.load_json(evaluate.ROOT / "configs/lfcc_lcnn.json")
        (self.root / "configs").mkdir(parents=True)
        (self.root / "configs/lfcc_lcnn.json").write_text(json.dumps(lcnn_cfg), encoding="utf-8")

        self.config = registry.load_json(registry.CONFIG)
        self.config.update(registry_path="reports/model_registry_v1.json", t22_report="t22.json", locks_dir="locks")
        self.config["dev"] = {
            "manifest": "data/fake_dev.csv",
            "manifest_sha256": manifest_sha,
            "artifact": "data/fake_dev_packed",
            "samples": 4,
            "shards": 1,
        }
        self.config["test"] = {
            "manifest": "data/fake_test.csv",
            "manifest_sha256": "c" * 64,
            "artifact": "data/fake_test_packed",
            "samples": 4,
        }

        b0_target = self.root / "a" / "b" / "checkpoint.pt"
        b0_target.parent.mkdir(parents=True)
        b0_model = build_lcnn_from_config(lcnn_cfg)
        torch.save({"model": b0_model.state_dict()}, b0_target)

        self.entries: list[dict[str, object]] = []
        (self.root / "ckpt").mkdir()
        for spec in self.config["required_models"]:
            name = registry.model_id(spec)
            if name == "B0-v2-seed2026":
                rel_ckpt = r"a\b\checkpoint.pt"
                ckpt_file = b0_target
            else:
                rel_ckpt = rf"ckpt\{name}.pt"
                ckpt_file = self.root / "ckpt" / f"{name}.pt"
                ckpt_file.write_bytes(b"ckpt " + name.encode("utf-8"))
            self.entries.append(
                {
                    **spec,
                    "model_id": name,
                    "status": "present",
                    "claude_verified": True,
                    "checkpoint": rel_ckpt,
                    "checkpoint_sha256": registry.sha256_file(ckpt_file),
                    "decision_threshold": 0.5,
                    "source_report_sha256": "d" * 64,
                }
            )

        self.registry_path = self.root / self.config["registry_path"]
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        reg_payload = {
            "decision": "D032",
            "role": "official",
            "complete": True,
            "protocol_sha256": registry.protocol_sha256(self.config),
            "entries": self.entries,
        }
        self.registry_path.write_text(json.dumps(reg_payload), encoding="utf-8")
        self.config["registry_sha256"] = registry.sha256_file(self.registry_path)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_verify_permit_and_models_load_accept_backslash_checkpoint(self) -> None:
        permit_path = self.root / "permit.json"
        permit = evaluate.write_permit(
            self.config,
            "dev",
            ["B0-v2-seed2026"],
            ["original"],
            permit_path,
            self.root,
        )
        self.assertEqual(permit["models"][0]["checkpoint"], r"a\b\checkpoint.pt")

        verified = evaluate.verify_permit(
            permit,
            self.config,
            self.registry_path,
            self.root,
            self.root / "data",
            None,
            None,
            "cpu",
            None,
        )
        self.assertEqual(len(verified["plan"]), 1)

        loader = evaluate.Models(
            verified["registry"]["entries"],
            self.root,
            device="cpu",
            checkpoint_root=self.root,
        )
        loaded_model = loader.load("B0-v2-seed2026")
        self.assertIsInstance(loaded_model, torch.nn.Module)
        self.assertIn("B0-v2-seed2026", loader.b0)


if __name__ == "__main__":
    unittest.main()
