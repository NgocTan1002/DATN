"""Kiểm thử cho deploy/kaggle/eval_runner.py (chỉ dùng dữ liệu giả rất nhỏ trong thư mục tạm)."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from deploy.kaggle import eval_runner


def _sha(path: Path) -> str:
    return eval_runner.sha256_file(path)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class EvalRunnerUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_root = Path(__file__).resolve().parents[1] / ".cache" / "kaggle_eval01" / "temp_runner_tests"
        temp_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=temp_root)
        self.root = Path(self.tmp.name)
        self.input_root = self.root / "input"
        self.working_root = self.root / "working"
        self.input_root.mkdir()

        # Source dataset giả
        self.source_dir = self.input_root / "doanttnt-eval-source"
        (self.source_dir / "scripts").mkdir(parents=True)
        (self.source_dir / "configs").mkdir(parents=True)
        (self.source_dir / "reports").mkdir(parents=True)
        (self.source_dir / "data" / "manifests").mkdir(parents=True)

        fake_eval_py = (
            "import argparse, json, os\n"
            "from pathlib import Path\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--permit', required=True)\n"
            "p.add_argument('--config', required=True)\n"
            "p.add_argument('--registry', required=True)\n"
            "p.add_argument('--data-root', required=True)\n"
            "p.add_argument('--checkpoint-root', required=True)\n"
            "p.add_argument('--weights-dir', required=True)\n"
            "p.add_argument('--reference-root', required=True)\n"
            "p.add_argument('--device', required=True)\n"
            "p.add_argument('--output-dir', required=True)\n"
            "p.add_argument('--models', nargs='+', required=True)\n"
            "p.add_argument('--conditions', nargs='+')\n"
            "p.add_argument('--limit', type=int)\n"
            "a = p.parse_args()\n"
            "split = json.loads(Path(a.permit).read_text(encoding='utf-8'))['split']\n"
            "out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
            "for m in a.models:\n"
            "    for c in (a.conditions or ['original']):\n"
            "        (out / f'{split}__{m}__{c}.json').write_text(\n"
            "            json.dumps({'complete': True, 'model_id': m, 'condition': c, 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}),\n"
            "            encoding='utf-8')\n"
        )
        (self.source_dir / "scripts" / "evaluate_full_split.py").write_text(fake_eval_py, encoding="utf-8")
        _write_json(self.source_dir / "configs" / "test_evaluation.json", {"schema_version": 1, "decision": "D032"})
        _write_json(
            self.source_dir / "reports" / "model_registry_v1.json",
            {
                "entries": [
                    {
                        "model_id": "X1-L8-lr3e-5-seed2026",
                        "family": "X1",
                        "checkpoint": r"kaggle_outputs\run_a\checkpoint.pt",
                    },
                    {
                        "model_id": "X0-seed2026",
                        "family": "X0",
                        "checkpoint": r"kaggle_outputs\run_b\checkpoint.pt",
                    },
                    {
                        "model_id": "disguised-model",
                        "family": "B0-v2",
                        "checkpoint": r"checkpoints\b0\checkpoint.pt",
                    },
                ]
            },
        )
        (self.source_dir / "data" / "manifests" / "closed_dev_full_v1.csv").write_text(
            "file,speaker_id,utt_type,binary_label,shard\n", encoding="utf-8"
        )
        manifest_files = []
        for path in sorted(p for p in self.source_dir.rglob("*") if p.is_file()):
            manifest_files.append(
                {
                    "path": path.relative_to(self.source_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha(path),
                }
            )
        _write_json(self.source_dir / "eval_manifest.json", {"schema_version": 1, "files": manifest_files})
        self.manifest_sha = _sha(self.source_dir / "eval_manifest.json")

        # Permit, checkpoints, data, weights, offline_deps giả
        self.permit_dir = self.input_root / "doanttnt-eval-permit-dev"
        _write_json(
            self.permit_dir / "permit_dev.json",
            {"schema_version": 1, "split": "dev", "permit_sha256": "a" * 64, "models": []},
        )
        self.ckpt_dir = self.input_root / "doanttnt-eval-dev-ckpt"
        (self.ckpt_dir / "kaggle_outputs" / "run_a").mkdir(parents=True)
        (self.ckpt_dir / "kaggle_outputs" / "run_a" / "checkpoint.pt").write_bytes(b"ckpt_a")
        (self.ckpt_dir / "kaggle_outputs" / "run_b").mkdir(parents=True)
        (self.ckpt_dir / "kaggle_outputs" / "run_b" / "checkpoint.pt").write_bytes(b"ckpt_b")

        self.packed_dir = self.input_root / "doanttnt-t14-packed" / "closed_dev_full_v1"
        self.packed_dir.mkdir(parents=True)
        (self.packed_dir / "index.csv").write_text("file\n", encoding="utf-8")
        (self.packed_dir / "metadata.json").write_text("{}", encoding="utf-8")
        (self.packed_dir / "waveforms.f32").write_bytes(b"01234567")

        self.weights_dir = self.input_root / "doanttnt-t14-weights"
        self.weights_dir.mkdir(parents=True)
        (self.weights_dir / "pytorch_model.bin").write_bytes(b"weights")

        self.offline_dir = self.input_root / "doanttnt-t14-offline-deps"
        (self.offline_dir / "wheels").mkdir(parents=True)
        wheel = self.offline_dir / "wheels" / "dummy.whl"
        wheel.write_bytes(b"wheel")
        _write_json(
            self.offline_dir / "offline_manifest.json",
            {"files": {"wheels/dummy.whl": {"bytes": wheel.stat().st_size, "sha256": _sha(wheel)}}},
        )

        self.config = {
            "schema_version": 1,
            "split": "dev",
            "source_dataset": "ngctnnguyn1111/doanttnt-eval-source",
            "bundle_manifest_sha256": self.manifest_sha,
            "permit": {"dataset": "ngctnnguyn1111/doanttnt-eval-permit-dev", "file": "permit_dev.json"},
            "registry": "reports/model_registry_v1.json",
            "config": "configs/test_evaluation.json",
            "checkpoint_datasets": ["ngctnnguyn1111/doanttnt-eval-dev-ckpt"],
            "reference_in_checkpoint_dataset": True,
            "data_links": [
                {
                    "dataset": "ngctnnguyn1111/doanttnt-t14-packed",
                    "subpath": "closed_dev_full_v1",
                    "link_as": "closed_dev_full_v1",
                }
            ],
            "manifest_file": {
                "dataset": "ngctnnguyn1111/doanttnt-eval-source",
                "subpath": "data/manifests/closed_dev_full_v1.csv",
                "link_as": "closed_dev_full_v1.csv",
            },
            "weights": {"dataset": "ngctnnguyn1111/doanttnt-t14-weights"},
            "offline_deps": {"dataset": "ngctnnguyn1111/doanttnt-t14-offline-deps"},
            "expect_gpu_substring": "T4",
            "assignments": {"0": ["X1-L8-lr3e-5-seed2026"]},
            "conditions": ["original"],
            "limit": None,
            "output_subdir": "out",
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_validate_config_rules(self) -> None:
        eval_runner.validate_eval_config(self.config, visible_gpu_count=1)

        bad_test_no_permit = deepcopy(self.config)
        bad_test_no_permit["split"] = "test"
        bad_test_no_permit.pop("permit")
        with self.assertRaisesRegex(ValueError, "permit"):
            eval_runner.validate_eval_config(bad_test_no_permit)

        bad_test_limit = deepcopy(self.config)
        bad_test_limit["split"] = "test"
        bad_test_limit["manifest_file"]["link_as"] = "closed_test_full_v1.csv"
        bad_test_limit["limit"] = 10
        with self.assertRaisesRegex(ValueError, "limit"):
            eval_runner.validate_eval_config(bad_test_limit)

        for bad_path in ("../secret", "/abs/path", r"C:\win\path", r"a\..\b"):
            cfg = deepcopy(self.config)
            cfg["registry"] = bad_path
            with self.assertRaises(ValueError):
                eval_runner.validate_eval_config(cfg)

        bad_dup = deepcopy(self.config)
        bad_dup["assignments"] = {"0": ["X1-L8-lr3e-5-seed2026"], "1": ["X1-L8-lr3e-5-seed2026"]}
        with self.assertRaisesRegex(ValueError, "trùng"):
            eval_runner.validate_eval_config(bad_dup)

        for b0_id in ("B0-v2-seed2026", "scale2-B0-v2-seed2027"):
            bad_b0 = deepcopy(self.config)
            bad_b0["assignments"] = {"0": [b0_id]}
            with self.assertRaisesRegex(ValueError, "B0"):
                eval_runner.validate_eval_config(bad_b0)

        bad_dev_test_path = deepcopy(self.config)
        bad_dev_test_path["data_links"][0]["subpath"] = "closed_test_full_v1"
        with self.assertRaisesRegex(ValueError, "closed_test"):
            eval_runner.validate_eval_config(bad_dev_test_path)

        bad_gpu_count = deepcopy(self.config)
        bad_gpu_count["assignments"] = {"0": ["X1-L8-lr3e-5-seed2026"], "1": ["X0-seed2026"]}
        with self.assertRaisesRegex(ValueError, "vượt quá số GPU"):
            eval_runner.validate_eval_config(bad_gpu_count, visible_gpu_count=1)

    def test_find_dataset_root_direct_nested_missing_and_ambiguous(self) -> None:
        self.assertEqual(eval_runner.find_dataset_root(self.input_root, "ngctnnguyn1111/doanttnt-eval-source"), self.source_dir)

        nested_root = self.root / "nested_input"
        nested_target = nested_root / "ngctnnguyn1111" / "my-slug" / "versions" / "1" / "my-slug"
        (nested_root / "wrapper" / "unique-slug").mkdir(parents=True)
        self.assertEqual(
            eval_runner.find_dataset_root(nested_root, "ngctnnguyn1111/unique-slug"),
            nested_root / "wrapper" / "unique-slug",
        )

        with self.assertRaisesRegex(RuntimeError, "Thiếu dataset"):
            eval_runner.find_dataset_root(nested_root, "ngctnnguyn1111/nonexistent-slug")

        (nested_root / "a" / "dup-slug").mkdir(parents=True)
        (nested_root / "b" / "dup-slug").mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError, "không duy nhất"):
            eval_runner.find_dataset_root(nested_root, "ngctnnguyn1111/dup-slug")

    def test_source_bundle_tampered_byte_rejected_before_data_or_bootstrap(self) -> None:
        target_py = self.source_dir / "scripts" / "evaluate_full_split.py"
        original = target_py.read_bytes()
        target_py.write_bytes(original[:-1] + (b"X" if not original.endswith(b"X") else b"Y"))

        with patch.object(eval_runner, "bootstrap_offline_env", side_effect=AssertionError("Không được bootstrap")):
            with patch.object(eval_runner, "stage_data_root", side_effect=AssertionError("Không được mở dữ liệu")):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    eval_runner.run_eval(self.config, input_root=self.input_root, working_root=self.working_root)

    def test_registry_b0_and_missing_model_rejected(self) -> None:
        bad_cfg = deepcopy(self.config)
        bad_cfg["assignments"] = {"0": ["disguised-model"]}
        with self.assertRaisesRegex(ValueError, "họ B0"):
            eval_runner.verify_source_bundle(self.source_dir, self.manifest_sha, bad_cfg)

        missing_cfg = deepcopy(self.config)
        missing_cfg["assignments"] = {"0": ["nonexistent-model"]}
        with self.assertRaisesRegex(ValueError, "không tồn tại"):
            eval_runner.verify_source_bundle(self.source_dir, self.manifest_sha, missing_cfg)

    def test_stage_data_and_checkpoints_with_symlink_fallback_threshold(self) -> None:
        data_root = self.working_root / "data_root"
        ckpt_root = self.working_root / "ckpt_root"
        roots = eval_runner.resolve_input_roots(self.config, self.input_root)

        self.assertEqual(eval_runner.MAX_FALLBACK_COPY_BYTES, 64 * 1024 * 1024)
        with patch.object(os, "symlink", side_effect=OSError("symlink disabled")):
            eval_runner.stage_data_root(self.config, roots, data_root)
            self.assertTrue((data_root / "closed_dev_full_v1.csv").is_file())
            self.assertTrue((data_root / "closed_dev_full_v1" / "waveforms.f32").is_file())
            self.assertTrue((data_root / "wav2vec2-xls-r-300m" / "pytorch_model.bin").is_file())

            eval_runner.stage_checkpoint_root(self.config["checkpoint_datasets"], roots, ckpt_root)
            self.assertTrue((ckpt_root / "kaggle_outputs" / "run_a" / "checkpoint.pt").is_file())

            # File >= ngưỡng 64 MiB (giảm ngưỡng trong test để không tạo file 64 MiB thật) phải bị từ chối
            (self.packed_dir / "waveforms.f32").write_bytes(b"x" * 2048)
            data_root2 = self.working_root / "data_root_big"
            with patch.object(eval_runner, "MAX_FALLBACK_COPY_BYTES", 1024):
                with self.assertRaisesRegex(RuntimeError, "64 MiB"):
                    eval_runner.stage_data_root(self.config, roots, data_root2)

    def test_gpu_name_must_contain_expect_substring(self) -> None:
        def fake_probe(_py: Path, _env: dict[str, str]) -> dict[str, object]:
            return {
                "torch": "2.11.0+cu130",
                "cuda": "13.0",
                "numpy": "2.1.3",
                "transformers": "4.57.6",
                "gpu_count": 1,
                "gpu_names": ["NVIDIA L4"],
            }

        with self.assertRaisesRegex(RuntimeError, "T4"):
            eval_runner.probe_runtime_environment(
                Path(sys.executable),
                {"0": ["X1-L8-lr3e-5-seed2026"]},
                "T4",
                probe_fn=fake_probe,
                nvidia_smi_fn=lambda: "0, NVIDIA L4, 550.0, 23034 MiB",
            )

    def test_build_eval_command_no_limit_for_test_and_backslash_registry(self) -> None:
        test_cfg = deepcopy(self.config)
        test_cfg["split"] = "test"
        test_cfg["permit"] = {"dataset": "ngctnnguyn1111/doanttnt-eval-permit-dev", "file": "permit_dev.json"}
        test_cfg["manifest_file"]["link_as"] = "closed_test_full_v1.csv"
        test_cfg["limit"] = None
        test_cfg["assignments"] = {"0": ["X1-L8-lr3e-5-seed2026"], "1": ["X0-seed2026"]}
        specs = eval_runner.build_gpu_specs(
            test_cfg,
            python_exe=sys.executable,
            src_tree=self.working_root / "src_tree",
            permit_path=self.permit_dir / "permit_dev.json",
            data_root=self.working_root / "data_root",
            ckpt_root=self.working_root / "ckpt_root",
            reference_root=self.working_root / "src_tree",
            out_root=self.working_root / "out",
        )
        self.assertEqual([s["gpu"] for s in specs], ["0", "1"])
        self.assertNotIn("--limit", specs[0]["command"])
        self.assertIn("--models", specs[0]["command"])
        self.assertIn("X1-L8-lr3e-5-seed2026", specs[0]["command"])
        self.assertEqual(specs[1]["output_dir"], str(self.working_root / "out" / "gpu1"))

    def test_run_eval_parallel_collects_results_and_rejects_duplicate_filenames(self) -> None:
        cfg = deepcopy(self.config)
        cfg["assignments"] = {"0": ["X1-L8-lr3e-5-seed2026"], "1": ["X0-seed2026"]}

        def fake_probe(_py: Path, _env: dict[str, str]) -> dict[str, object]:
            return {
                "torch": "2.11.0+cu130",
                "cuda": "13.0",
                "numpy": "2.1.3",
                "transformers": "4.57.6",
                "gpu_count": 2,
                "gpu_names": ["Tesla T4", "Tesla T4"],
            }

        with patch.object(eval_runner, "bootstrap_offline_env", return_value=Path(sys.executable)):
            code, report = eval_runner.run_eval(
                cfg,
                input_root=self.input_root,
                working_root=self.working_root,
                probe_fn=fake_probe,
                nvidia_smi_fn=lambda: "0, Tesla T4\n1, Tesla T4",
            )
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["use_test"])
        self.assertEqual(len(report["results"]), 2)
        results_dir = self.working_root / "out" / "results"
        for item in report["results"]:
            target = results_dir / item["filename"]
            self.assertTrue(target.is_file())
            self.assertEqual(item["sha256"], _sha(target))
        self.assertTrue((self.working_root / "out" / "kaggle_eval_report.json").is_file())
        self.assertTrue((self.working_root / "out" / "pip_freeze.txt").is_file())

        # Từ chối trùng tên kết quả giữa 2 GPU
        dup_dir = self.root / "dup_collect"
        (dup_dir / "gpu0").mkdir(parents=True)
        (dup_dir / "gpu1").mkdir(parents=True)
        (dup_dir / "gpu0" / "dev__X1__original.json").write_text("{}", encoding="utf-8")
        (dup_dir / "gpu1" / "dev__X1__original.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "trùng tên"):
            eval_runner.collect_results({"0": dup_dir / "gpu0", "1": dup_dir / "gpu1"}, dup_dir / "results", "dev")

    def test_nonzero_gpu_exit_still_collects_other_gpu_results(self) -> None:
        cfg = deepcopy(self.config)
        cfg["assignments"] = {"0": ["X1-L8-lr3e-5-seed2026"], "1": ["X0-seed2026"]}
        work = self.root / "working_partial_fail"

        def fake_probe(_py: Path, _env: dict[str, str]) -> dict[str, object]:
            return {
                "torch": "2.11.0+cu130",
                "cuda": "13.0",
                "numpy": "2.1.3",
                "transformers": "4.57.6",
                "gpu_count": 2,
                "gpu_names": ["Tesla T4", "Tesla T4"],
            }

        # Ghi đè evaluate_full_split.py giả để GPU 1 thoát mã 2 nhưng GPU 0 vẫn ghi kết quả
        eval_py = self.source_dir / "scripts" / "evaluate_full_split.py"
        eval_py.write_text(
            "import argparse, json, os, sys\n"
            "from pathlib import Path\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--permit', required=True); p.add_argument('--config', required=True)\n"
            "p.add_argument('--registry', required=True); p.add_argument('--data-root', required=True)\n"
            "p.add_argument('--checkpoint-root', required=True); p.add_argument('--weights-dir', required=True)\n"
            "p.add_argument('--reference-root', required=True); p.add_argument('--device', required=True)\n"
            "p.add_argument('--output-dir', required=True); p.add_argument('--models', nargs='+', required=True)\n"
            "p.add_argument('--conditions', nargs='+'); p.add_argument('--limit', type=int)\n"
            "a = p.parse_args()\n"
            "if os.environ.get('CUDA_VISIBLE_DEVICES') == '1': sys.exit(2)\n"
            "out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
            "(out / f'dev__{a.models[0]}__original.json').write_text('{\"complete\": true}', encoding='utf-8')\n",
            encoding="utf-8",
        )
        # Cập nhật eval_manifest.json sau khi sửa file giả trong fixture
        mf = json.loads((self.source_dir / "eval_manifest.json").read_text(encoding="utf-8"))
        for item in mf["files"]:
            if item["path"] == "scripts/evaluate_full_split.py":
                item["bytes"] = eval_py.stat().st_size
                item["sha256"] = _sha(eval_py)
        _write_json(self.source_dir / "eval_manifest.json", mf)
        cfg["bundle_manifest_sha256"] = _sha(self.source_dir / "eval_manifest.json")

        with patch.object(eval_runner, "bootstrap_offline_env", return_value=Path(sys.executable)):
            code, report = eval_runner.run_eval(
                cfg,
                input_root=self.input_root,
                working_root=work,
                probe_fn=fake_probe,
                nvidia_smi_fn=lambda: "0, Tesla T4\n1, Tesla T4",
            )
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["exit_codes"], {"0": 0, "1": 2})
        self.assertEqual(len(report["results"]), 1)
        self.assertTrue((work / "out" / "results" / "dev__X1-L8-lr3e-5-seed2026__original.json").is_file())

    def test_plan_only_creates_nothing_and_skips_bootstrap(self) -> None:
        with patch.object(eval_runner, "bootstrap_offline_env", side_effect=AssertionError("Không được bootstrap")):
            with patch.object(eval_runner, "run_parallel_eval", side_effect=AssertionError("Không được chạy tiến trình con")):
                code, plan = eval_runner.run_eval(
                    self.config,
                    input_root=self.input_root,
                    working_root=self.working_root,
                    plan_only=True,
                )
        self.assertEqual(code, 0)
        self.assertTrue(plan["plan_only"])
        self.assertFalse(self.working_root.exists())
        self.assertEqual(len(plan["commands"]), 1)
        self.assertEqual(plan["commands"][0]["models"], ["X1-L8-lr3e-5-seed2026"])

    def test_embedded_config_preferred_over_cli_file(self) -> None:
        template = (Path(__file__).resolve().parents[1] / "deploy" / "kaggle" / "eval_runner.py").read_text(encoding="utf-8")
        embedded_cfg = deepcopy(self.config)
        embedded_cfg["output_subdir"] = "embedded_out"
        lines = template.splitlines(keepends=True)
        b_idx = next(i for i, line in enumerate(lines) if line.strip() == eval_runner.CONFIG_BEGIN_MARKER)
        e_idx = next(i for i, line in enumerate(lines) if line.strip() == eval_runner.CONFIG_END_MARKER)
        rendered = "".join([*lines[: b_idx + 1], json.dumps(embedded_cfg, indent=2) + "\n", *lines[e_idx:]])
        runner_copy = self.root / "embedded_runner.py"
        runner_copy.write_text(rendered, encoding="utf-8")
        cli_cfg_path = self.root / "cli_cfg.json"
        _write_json(cli_cfg_path, self.config)
        loaded = eval_runner.load_eval_config(cli_cfg_path, runner_path=runner_copy)
        self.assertEqual(loaded["output_subdir"], "embedded_out")


if __name__ == "__main__":
    unittest.main()
