"""REG-S2-01: kiểm thử registry phụ scale2 (D036 mục 7) trong thư mục tạm."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import build_model_registry as registry


def make_scale2_source(
    root: Path,
    spec: dict,
    index: int,
    *,
    train_samples: int = 31770,
    development_samples: int = 38777,
    decision: str = "D036",
) -> tuple[Path, Path]:
    generation = f"g-{index:032x}"
    report_path = root / spec["source_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    seed = spec["training_seed"]
    if spec["family"] == "B0-v2-scale2":
        ckpt_path = root / "checkpoints" / f"b0_v2_scale2_seed{seed}" / generation / "checkpoint.pt"
    else:
        ckpt_path = report_path.parent.parent / "checkpoints" / f"xlsr_scale2_{spec['run_id']}_seed{seed}" / generation / "checkpoint.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_bytes(f"scale2-{spec['family']}-{seed}".encode("utf-8"))
    report: dict = {
        "status": "early_stopped",
        "training_seed": seed,
        "train_samples": train_samples,
        "development_samples": development_samples,
        "source_tree_sha256": "c" * 64,
        "controller": {
            "best": {
                "generation": generation,
                "epoch": 4,
                "development": {"eer": 0.01 * index, "decision_threshold": 0.05 * index},
            }
        },
        "checkpoints": {
            "best": {
                "generation": generation,
                "checkpoint_sha256": registry.sha256_file(ckpt_path),
            }
        },
    }
    if spec["family"] == "B0-v2-scale2":
        report["decision"] = decision
    else:
        report["identity"] = {
            "run_id": spec["run_id"],
            "training_seed": seed,
            "data_seed": 2026,
            "source_tree_sha256": "c" * 64,
        }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report_path, ckpt_path


class Scale2RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = registry.ROOT / ".cache/reg_s2_01/temp_tests"
        temp.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=temp)
        self.root = Path(self.directory.name)
        self.config_path = registry.ROOT / "configs/test_evaluation_scale2.json"
        self.config = registry.load_json(self.config_path)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_real_scale2_config_valid_and_gate_open(self) -> None:
        registry.validate_config(self.config)
        self.assertEqual(self.config["decision"], "D036")
        self.assertTrue(self.config["test_gate_open"])
        self.assertIsInstance(self.config["registry_sha256"], str)
        self.assertRegex(self.config["registry_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            self.config["registry_sha256"],
            registry.sha256_file(registry.ROOT / self.config["registry_path"]),
        )
        self.assertEqual(self.config["registry_path"], "reports/model_registry_scale2.json")
        self.assertEqual(len(self.config["required_models"]), 6)
        self.assertEqual(self.config["train"]["samples"], 31770)
        self.assertEqual(
            set(self.config["claude_verified"]),
            {
                "scale2-B0-v2-seed2026",
                "scale2-B0-v2-seed2027",
                "scale2-B0-v2-seed2028",
                "scale2-X1-L8-lr3e-5-seed2026",
                "scale2-X1-L8-lr3e-5-seed2027",
                "scale2-X1-L8-lr3e-5-seed2028",
            },
        )

    def test_scale2_closed_gate_config_valid(self) -> None:
        closed = deepcopy(self.config)
        closed["test_gate_open"] = False
        registry.validate_config(closed)
        self.assertEqual(registry.protocol_sha256(closed), registry.protocol_sha256(self.config))

    def test_model_id_prefix_only_for_scale2_families(self) -> None:
        for spec in self.config["required_models"]:
            self.assertTrue(registry.model_id(spec).startswith("scale2-"))
        self.assertEqual(registry.model_id({"family": "B0-v2", "run_id": "B0-v2", "training_seed": 2026}), "B0-v2-seed2026")
        self.assertEqual(
            registry.model_id({"family": "X1", "run_id": "X1-L8-lr3e-5", "training_seed": 2027}),
            "X1-L8-lr3e-5-seed2027",
        )

    def test_validate_config_rejects_invalid_d036_configs(self) -> None:
        missing = deepcopy(self.config)
        missing["required_models"].pop()
        extra = deepcopy(self.config)
        extra["required_models"].append(deepcopy(extra["required_models"][0]))
        duplicate = deepcopy(self.config)
        duplicate["required_models"][1] = deepcopy(duplicate["required_models"][0])
        bad_run = deepcopy(self.config)
        bad_run["required_models"][0]["run_id"] = "B0-wrong"
        bad_train = deepcopy(self.config)
        bad_train["train"]["samples"] = 15885
        bad_cond = deepcopy(self.config)
        bad_cond["conditions_by_family"]["X1-scale2"] = ["original", "lowpass_7k"]
        test_path = deepcopy(self.config)
        test_path["required_models"][0]["source_report"] = "data/closed_test_report.json"

        cases = [
            ("missing", missing),
            ("extra", extra),
            ("duplicate", duplicate),
            ("bad_run", bad_run),
            ("bad_train", bad_train),
            ("bad_cond", bad_cond),
            ("test_path", test_path),
        ]
        for label, cfg in cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                registry.validate_config(cfg)

    def test_build_registry_paths_and_completeness(self) -> None:
        for i, spec in enumerate(self.config["required_models"], 1):
            make_scale2_source(self.root, spec, i)
        partial_cfg = deepcopy(self.config)
        partial_cfg["claude_verified"] = []
        partial = registry.build_registry(partial_cfg, self.root)
        self.assertFalse(partial["complete"])
        self.assertEqual(len(partial["entries"]), 6)

        draft = registry.build_registry(self.config, self.root)
        self.assertTrue(draft["complete"])
        self.assertFalse(draft["use_test"])
        self.assertEqual(draft["test_gate_open"], self.config["test_gate_open"])
        self.assertTrue(draft["test_gate_open"])
        registry.validate_registry(draft, self.config, complete=True)
        for gate_open in (False, True):
            with self.subTest(test_gate_open=gate_open):
                cfg_gate = deepcopy(self.config)
                cfg_gate["test_gate_open"] = gate_open
                draft_gate = registry.build_registry(cfg_gate, self.root)
                self.assertEqual(draft_gate["test_gate_open"], gate_open)
                self.assertFalse(draft_gate["use_test"])
                registry.validate_registry(draft_gate, cfg_gate, complete=True)
        for entry in draft["entries"]:
            self.assertEqual(entry["status"], "present")
            self.assertEqual(entry["train_samples"], 31770)
            self.assertTrue(entry["model_id"].startswith("scale2-"))
            gen = entry["generation"]
            seed = entry["training_seed"]
            if entry["family"] == "B0-v2-scale2":
                expected_ckpt = Path("checkpoints") / f"b0_v2_scale2_seed{seed}" / gen / "checkpoint.pt"
            else:
                rp = Path(entry["source_report"])
                expected_ckpt = rp.parent.parent / "checkpoints" / f"xlsr_scale2_{entry['run_id']}_seed{seed}" / gen / "checkpoint.pt"
            self.assertEqual(Path(entry["checkpoint"]), expected_ckpt)

        md_path = self.root / "draft_scale2.md"
        registry.write_markdown(md_path, draft)
        self.assertIn("Registry phụ scale2 (D036)", md_path.read_text(encoding="utf-8"))

    def test_build_registry_rejects_bad_samples_decision_and_sha(self) -> None:
        with self.subTest("bad_train_samples"):
            make_scale2_source(self.root, self.config["required_models"][0], 1, train_samples=15885)
            with self.assertRaisesRegex(ValueError, "train_samples"):
                registry.build_registry(self.config, self.root)

        with self.subTest("bad_b0_decision"):
            make_scale2_source(self.root, self.config["required_models"][0], 2, decision="D027")
            with self.assertRaisesRegex(ValueError, "decision == D036"):
                registry.build_registry(self.config, self.root)

        with self.subTest("bad_dev_samples"):
            make_scale2_source(self.root, self.config["required_models"][0], 3, development_samples=100)
            with self.assertRaisesRegex(ValueError, "development_samples"):
                registry.build_registry(self.config, self.root)

        with self.subTest("bad_checkpoint_sha"):
            _, ckpt = make_scale2_source(self.root, self.config["required_models"][0], 4)
            ckpt.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                registry.build_registry(self.config, self.root)

    def test_d032_and_d035_protocol_sha256_unchanged(self) -> None:
        for cfg_rel, reg_rel in (
            ("configs/test_evaluation.json", "reports/model_registry_v1.json"),
            ("configs/test_evaluation_x1r.json", "reports/model_registry_x1r.json"),
        ):
            cfg = registry.load_json(registry.ROOT / cfg_rel)
            reg = registry.load_json(registry.ROOT / reg_rel)
            self.assertEqual(registry.protocol_sha256(cfg), reg["protocol_sha256"])

        old_s2 = registry.protocol_sha256(self.config)
        self.config["test_gate_open"] = True
        self.config["registry_sha256"] = "f" * 64
        self.assertEqual(old_s2, registry.protocol_sha256(self.config))
        self.config["train"]["samples"] = 31771
        self.assertNotEqual(old_s2, registry.protocol_sha256(self.config))

    def test_cli_refuses_official_scale2_and_defaults_to_scale2_draft(self) -> None:
        with patch.object(registry, "ROOT", self.root), patch(
            "sys.argv", ["registry", "--config", str(self.config_path), "--output", str(self.root / "reports/model_registry_scale2.json")]
        ), patch.object(registry, "atomic_json") as write:
            self.assertEqual(registry.main(), 1)
        write.assert_not_called()

        for i, spec in enumerate(self.config["required_models"], 10):
            make_scale2_source(self.root, spec, i)
        cfg_copy = self.root / "cfg_s2.json"
        cfg_copy.write_text(json.dumps(self.config), encoding="utf-8")
        with patch.object(registry, "ROOT", self.root), patch("sys.argv", ["registry", "--config", str(cfg_copy)]):
            self.assertEqual(registry.main(), 0)
        default_out = self.root / "reports/model_registry_scale2_draft.json"
        self.assertTrue(default_out.is_file())
        self.assertTrue(default_out.with_suffix(".md").is_file())

    def test_freeze_registry_d036_in_temp_dir(self) -> None:
        for i, spec in enumerate(self.config["required_models"], 20):
            make_scale2_source(self.root, spec, i)
        draft = registry.build_registry(self.config, self.root)
        draft_path = self.root / "draft_scale2.json"
        registry.atomic_json(draft_path, draft)
        frozen = registry.freeze_registry(self.config, draft, draft_path, self.root)
        self.assertEqual(frozen["role"], "official")
        self.assertEqual(frozen["decision"], "D036")
        self.assertEqual(len(frozen["entries"]), 6)
        self.assertEqual(frozen["entries"], draft["entries"])
        md_path = self.root / "official_scale2.md"
        registry.write_official_markdown(md_path, frozen)
        text = md_path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# Registry chính thức — Registry phụ scale2 (D036)"))
        self.assertNotIn("snapshot chưa đầy đủ", text)


if __name__ == "__main__":
    unittest.main()
