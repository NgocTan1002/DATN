"""REG-S2-02: kiểm thử đánh giá và cấp phép D036 (scale2) trên fixture thư mục tạm."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import build_model_registry as registry
from scripts import evaluate_full_split as evaluate

PINNED = {"torch": "2.11.0+cu130", "cuda": "13.0", "transformers": "4.57.6", "numpy": "2.1.3"}
B0_S2 = "scale2-B0-v2-seed2026"
X1_S2 = "scale2-X1-L8-lr3e-5-seed2026"


class Scale2EvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = evaluate.ROOT / ".cache/reg_s2_02/temp_tests"
        temp.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=temp)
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

        self.d032_config = registry.load_json(registry.CONFIG)
        self.d032_config.update(test_gate_open=True, registry_path="reports/model_registry_v1.json", t22_report="t22.json", locks_dir="locks_v1")
        self.d032_config["pre_test_checks"] = {k: True for k in self.d032_config["pre_test_checks"]}
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        (self.root / "configs/test_evaluation.json").write_text(json.dumps(self.d032_config), encoding="utf-8")

        self.config = registry.load_json(registry.ROOT / "configs/test_evaluation_scale2.json")
        self.config.update(registry_path="reports/model_registry_scale2.json", locks_dir="locks_scale2", t22_report="t22.json")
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

        self.entries = []
        (self.root / "ckpt").mkdir()
        for spec in self.config["required_models"]:
            name = registry.model_id(spec)
            ckpt = self.root / "ckpt" / f"{name}.pt"
            ckpt.write_bytes(b"ckpt " + name.encode("utf-8"))
            self.entries.append(
                {
                    **spec,
                    "model_id": name,
                    "status": "present",
                    "claude_verified": True,
                    "checkpoint": f"ckpt/{name}.pt",
                    "checkpoint_sha256": registry.sha256_file(ckpt),
                    "decision_threshold": 0.5,
                    "source_report_sha256": "d" * 64,
                    "train_samples": 31770,
                    "development_samples": 38777,
                }
            )
        self.registry = {
            "decision": "D036",
            "role": "official",
            "complete": True,
            "protocol_sha256": registry.protocol_sha256(self.config),
            "entries": self.entries,
        }
        self._write_registry()

    def tearDown(self) -> None:
        self.directory.cleanup()

    def _write_registry(self) -> None:
        path = self.root / self.config["registry_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.registry), encoding="utf-8")
        self.config["registry_sha256"] = registry.sha256_file(path)

    def test_base_family_and_allowed_families(self) -> None:
        self.assertEqual(evaluate.base_family("B0-v2-scale2"), "B0-v2")
        self.assertEqual(evaluate.base_family("X1-scale2"), "X1")
        for fam in ("B0-v2", "X0", "X1", "X1R"):
            self.assertEqual(evaluate.base_family(fam), fam)

        self.assertEqual(evaluate._allowed_families("D036"), {"B0-v2-scale2", "X1-scale2"})
        self.assertEqual(evaluate._allowed_families("D035"), {"X1R"})
        self.assertEqual(evaluate._allowed_families("D032"), {"B0-v2", "X0", "X1"})

        bad_reg = deepcopy(self.registry)
        bad_reg["entries"][0]["family"] = "X1"
        path = self.root / self.config["registry_path"]
        path.write_text(json.dumps(bad_reg), encoding="utf-8")
        bad_cfg = deepcopy(self.config)
        bad_cfg["registry_sha256"] = registry.sha256_file(path)
        bad_cfg["conditions_by_family"]["X1"] = ["original"]
        with patch.object(evaluate, "validate_config"), patch.object(evaluate, "validate_registry"):
            with self.assertRaisesRegex(ValueError, "Họ mô hình không khớp"):
                evaluate.run(bad_cfg, bad_reg, "dev", [B0_S2], None, None, self.root / "bad.json", root=self.root)
            with self.assertRaisesRegex(ValueError, "Chỉ cấp phép mục present"):
                evaluate.write_permit(bad_cfg, "dev", [B0_S2], None, self.root / "bad_permit.json", root=self.root)

    def test_b0_scale2_refused_with_cuda(self) -> None:
        with patch.dict(evaluate._DEVICE_OVERRIDES, {"cuda_available": True, "gpu_name": "L4", "pinned": PINNED, "versions": PINNED}):
            with self.assertRaisesRegex(ValueError, "B0-v2 chỉ được chấm trên CPU"):
                evaluate.check_device("cuda", {"B0-v2-scale2"}, pinned=PINNED, versions=PINNED, cuda_available=True, gpu_name="L4")
            ok_x1 = evaluate.check_device("cuda", {"X1-scale2"}, pinned=PINNED, versions=PINNED, cuda_available=True, gpu_name="L4")
            self.assertEqual(ok_x1["device"], "cuda")

        models = evaluate.Models([self.entries[0]], self.root, device="cuda")
        with self.assertRaisesRegex(ValueError, "B0-v2 chỉ được chấm trên CPU"):
            models.load(B0_S2)

        permit_path = self.root / "permit_b0.json"
        evaluate.write_permit(self.config, "dev", [B0_S2], None, permit_path, self.root)
        opener = Mock(side_effect=AssertionError("Không được mở dữ liệu"))
        with patch.dict(evaluate._DEVICE_OVERRIDES, {"cuda_available": True, "gpu_name": "L4", "pinned": PINNED, "versions": PINNED}):
            with self.assertRaisesRegex(ValueError, "B0-v2 chỉ được chấm trên CPU"):
                evaluate.run_with_permit(
                    permit_path,
                    self.config,
                    self.root / self.config["registry_path"],
                    self.root / "data",
                    self.root,
                    "cuda",
                    self.root / "out",
                    root=self.root,
                    opener=opener,
                )
        opener.assert_not_called()

    def test_reproduction_criteria_for_b0_and_x1_scale2(self) -> None:
        ref = {"a": {"score": 0.2}, "b": {"score": 0.8}}
        b0_rec = [
            {"file": "a", "score": 0.2 + 1e-6, "raw_logit": 0.0},
            {"file": "b", "score": 0.8 - 1e-6, "raw_logit": 0.0},
        ]
        res_b0 = evaluate.reproduction(b0_rec, ref, 0.5, "B0-v2-scale2")
        self.assertTrue(res_b0["passed"])
        self.assertEqual(res_b0["decision_flips"], 0)
        self.assertIn("max_abs_probability_difference", res_b0)

        b0_fail = evaluate.reproduction(
            [{"file": "a", "score": 0.21, "raw_logit": 0.0}, {"file": "b", "score": 0.8, "raw_logit": 0.0}],
            ref,
            0.5,
            "B0-v2-scale2",
        )
        self.assertFalse(b0_fail["passed"])

        # X1-scale2 dùng tiêu chí D034 giống mọi họ XLS-R (2026-11-24).
        x1_prob = float(np.float32(1e-8))
        raw_pass = math.log(x1_prob / (1.0 - x1_prob)) + 0.02
        res_x1 = evaluate.reproduction(
            [{"file": "a", "score": 1e-8, "raw_logit": raw_pass}],
            {"a": {"score": x1_prob}},
            0.5,
            "X1-scale2",
        )
        self.assertTrue(res_x1["passed"])
        self.assertEqual(res_x1["criterion"], "D034")

        raw_fail = math.log(x1_prob / (1.0 - x1_prob)) + 0.08
        res_x1_fail = evaluate.reproduction(
            [{"file": "a", "score": 1e-8, "raw_logit": raw_fail}],
            {"a": {"score": x1_prob}},
            0.5,
            "X1-scale2",
        )
        self.assertFalse(res_x1_fail["passed"])

    def test_authorize_test_d036_gates_and_no_spurious_locks(self) -> None:
        with self.subTest("scale2_gate_closed"):
            cfg_closed = deepcopy(self.config)
            cfg_closed["test_gate_open"] = False
            cfg_closed["locks_dir"] = "locks_s2_closed"
            with self.assertRaisesRegex(ValueError, "đóng"):
                evaluate.authorize_test(cfg_closed, [X1_S2], self.root)
            self.assertFalse((self.root / cfg_closed["locks_dir"]).exists())

        cfg_open = deepcopy(self.config)
        cfg_open["test_gate_open"] = True

        with self.subTest("d032_gate_closed"):
            cfg = deepcopy(cfg_open)
            cfg["locks_dir"] = "locks_d032_closed"
            d032_closed = deepcopy(self.d032_config)
            d032_closed["test_gate_open"] = False
            (self.root / "configs/test_evaluation.json").write_text(json.dumps(d032_closed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "D032 đang đóng"):
                evaluate.authorize_test(cfg, [X1_S2], self.root)
            self.assertFalse((self.root / cfg["locks_dir"]).exists())

        with self.subTest("d032_missing_pre_test_check"):
            cfg = deepcopy(cfg_open)
            cfg["locks_dir"] = "locks_d032_check"
            d032_bad_check = deepcopy(self.d032_config)
            d032_bad_check["pre_test_checks"]["t22_claude_verified"] = False
            (self.root / "configs/test_evaluation.json").write_text(json.dumps(d032_bad_check), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "D032 mục8"):
                evaluate.authorize_test(cfg, [X1_S2], self.root)
            self.assertFalse((self.root / cfg["locks_dir"]).exists())

        with self.subTest("both_gates_open_creates_scale2_lock"):
            cfg = deepcopy(cfg_open)
            cfg["locks_dir"] = "locks_both_open"
            locks_dir = self.root / cfg["locks_dir"]
            (self.root / "configs/test_evaluation.json").write_text(json.dumps(self.d032_config), encoding="utf-8")
            reg = evaluate.authorize_test(cfg, [X1_S2], self.root)
            self.assertEqual(reg["decision"], "D036")
            self.assertTrue((locks_dir / f"{X1_S2}.lock").is_file())
            with self.assertRaisesRegex(ValueError, "Đã có khóa"):
                evaluate.authorize_test(cfg, [X1_S2], self.root)

    def test_write_permit_d036_dev_defaults_and_closed_test_refused(self) -> None:
        cfg_closed = deepcopy(self.config)
        cfg_closed["test_gate_open"] = False

        permit_path = self.root / "permit_dev.json"
        permit = evaluate.write_permit(cfg_closed, "dev", [B0_S2, X1_S2], None, permit_path, self.root)
        self.assertEqual(permit["decision"], "D036")
        self.assertEqual(permit["split"], "dev")
        self.assertEqual([m["conditions"] for m in permit["models"]], [["original"], ["original"]])
        self.assertFalse((self.root / cfg_closed["locks_dir"]).exists())

        test_permit = self.root / "permit_test.json"
        with patch.object(Path, "open", side_effect=AssertionError("Không mở file")):
            with self.assertRaisesRegex(ValueError, "đóng"):
                evaluate.write_permit(cfg_closed, "test", None, None, test_permit, self.root)
        self.assertFalse(test_permit.exists())
        self.assertFalse((self.root / cfg_closed["locks_dir"]).exists())

    def test_choose_indices_b0_vs_x1_scale2(self) -> None:
        rows = [{"file": f"f{i}.wav"} for i in range(6)]
        idx_b0, sel_b0, sub_b0 = evaluate.choose_indices("dev", "B0-v2-scale2", rows, 2)
        self.assertEqual((idx_b0, sel_b0, sub_b0), ([0, 1], "first_manifest_rows", False))

        with patch.object(evaluate.shared, "subset_indices", return_value=[3, 1, 4]), patch.object(
            evaluate.shared, "file_list_sha", return_value=evaluate.shared.SUBSET_SHA
        ):
            idx_x1, sel_x1, sub_x1 = evaluate.choose_indices("dev", "X1-scale2", rows, 2)
        self.assertEqual((idx_x1, sel_x1, sub_x1), ([3, 1], "first_rows_of_T19b_subset", True))

    def test_main_uses_scale2_draft_when_registry_omitted(self) -> None:
        out_path = self.root / "out.json"
        cfg_file = self.root / "cfg.json"
        cfg_file.write_text(json.dumps(self.config), encoding="utf-8")
        draft_file = self.root / "draft_s2.json"
        draft_file.write_text(json.dumps(self.registry), encoding="utf-8")
        argv = ["evaluate_full_split.py", "--config", str(cfg_file), "--split", "dev", "--output", str(out_path)]
        with patch.object(sys, "argv", argv), patch.object(evaluate, "SCALE2_DRAFT", draft_file), patch.object(
            evaluate.torch, "set_num_interop_threads"
        ), patch.object(
            evaluate, "run", return_value={"status": "complete", "models": {}, "wall_seconds": 0.1}
        ) as run_mock:
            self.assertEqual(evaluate.main(), 0)
        self.assertEqual(run_mock.call_args.args[1]["decision"], "D036")


if __name__ == "__main__":
    unittest.main()
