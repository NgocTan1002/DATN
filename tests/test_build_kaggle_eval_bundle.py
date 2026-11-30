"""Kiểm thử cho scripts/build_kaggle_eval_bundle.py (dùng repo git và fixture giả trong thư mục tạm)."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts import build_kaggle_eval_bundle as bundler
from scripts.build_model_registry import sha256_file
from scripts.evaluate_full_split import permit_digest


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class BuildKaggleEvalBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_root = Path(__file__).resolve().parents[1] / ".cache" / "kaggle_eval01" / "temp_bundle_tests"
        temp_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=temp_root)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.worktree_w = self.root / "xlsr_w"
        self.out_root = self.root / "out"

        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "configs").mkdir(parents=True)
        (self.repo / "reports").mkdir(parents=True)
        (self.repo / "data" / "manifests").mkdir(parents=True)

        (self.repo / "scripts" / "evaluate_full_split.py").write_text("# eval\n", encoding="utf-8")
        (self.repo / "src" / "__init__.py").write_text("", encoding="utf-8")
        dev_manifest = self.repo / "data" / "manifests" / "closed_dev_full_v1.csv"
        dev_manifest.write_text("file,speaker_id,utt_type,binary_label,shard\n", encoding="utf-8")
        dev_manifest_sha = sha256_file(dev_manifest)
        _write_json(
            self.repo / "configs" / "test_evaluation.json",
            {"schema_version": 1, "decision": "D032", "dev": {"manifest_sha256": dev_manifest_sha}},
        )

        # Checkpoint và source_report giả trên repo
        self.ckpt_rel = r"kaggle_outputs\run_x1\checkpoints\g-1\checkpoint.pt"
        self.report_rel = "kaggle_outputs/run_x1/reports/run_x1.json"
        ckpt_file = self.repo / Path(*self.ckpt_rel.split("\\"))
        report_file = self.repo / self.report_rel
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        ckpt_file.write_bytes(b"fake_x1_ckpt")
        report_file.write_text('{"status": "early_stopped"}', encoding="utf-8")

        b0_ckpt = self.repo / "checkpoints" / "b0" / "checkpoint.pt"
        b0_ckpt.parent.mkdir(parents=True, exist_ok=True)
        b0_ckpt.write_bytes(b"fake_b0_ckpt")

        self.registry_path = self.repo / "reports" / "model_registry_v1.json"
        _write_json(
            self.registry_path,
            {
                "entries": [
                    {
                        "model_id": "X1-L8-lr3e-5-seed2026",
                        "family": "X1",
                        "checkpoint": self.ckpt_rel,
                        "checkpoint_sha256": sha256_file(ckpt_file),
                        "source_report": self.report_rel,
                        "source_report_sha256": sha256_file(report_file),
                    },
                    {
                        "model_id": "B0-v2-seed2026",
                        "family": "B0-v2",
                        "checkpoint": r"checkpoints\b0\checkpoint.pt",
                        "checkpoint_sha256": sha256_file(b0_ckpt),
                        "source_report": "reports/b0.json",
                        "source_report_sha256": "0" * 64,
                    },
                ]
            },
        )
        _write_json(self.repo / "reports" / "model_registry_x1r.json", {"entries": []})
        _write_json(self.repo / "reports" / "model_registry_scale2.json", {"entries": []})

        subprocess.run(["git", "-C", str(self.repo), "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "Test"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(self.repo), "add", "scripts", "src", "configs", "reports"],
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "-C", str(self.repo), "commit", "-m", "init"], check=True, capture_output=True)

        (self.worktree_w / "colab").mkdir(parents=True)
        (self.worktree_w / "colab" / "xlsr_colab_entry.py").write_text("EXPECTED_TORCH_FULL = '2.11.0+cu130'\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_permit(self, split: str = "dev", *, include_lock: bool = False) -> Path:
        permit: dict[str, object] = {
            "schema_version": 1,
            "split": split,
            "decision": "D032",
            "models": [
                {
                    "model_id": "X1-L8-lr3e-5-seed2026",
                    "family": "X1",
                    "checkpoint": self.ckpt_rel,
                    "checkpoint_sha256": sha256_file(self.repo / Path(*self.ckpt_rel.split("\\"))),
                    "conditions": ["original"],
                }
            ],
        }
        if include_lock:
            permit["lock_sha256"] = {"X1-L8-lr3e-5-seed2026": "b" * 64}
        permit["permit_sha256"] = permit_digest(permit)
        path = self.root / f"permit_{split}.json"
        _write_json(path, permit)
        return path

    def test_source_bundle_and_include_dev_manifest(self) -> None:
        res = bundler.build_source_bundle(
            output_root=self.out_root,
            repo_root=self.repo,
            commit="HEAD",
            xlsr_worktree=self.worktree_w,
            include_dev_manifest=True,
        )
        bundle_dir = Path(res["bundle_dir"])
        manifest = json.loads((bundle_dir / "eval_manifest.json").read_text(encoding="utf-8"))
        paths = {item["path"]: item["sha256"] for item in manifest["files"]}
        self.assertIn("colab/xlsr_colab_entry.py", paths)
        self.assertIn("data/manifests/closed_dev_full_v1.csv", paths)
        self.assertIn("scripts/evaluate_full_split.py", paths)
        self.assertEqual(
            paths["colab/xlsr_colab_entry.py"],
            sha256_file(self.worktree_w / "colab" / "xlsr_colab_entry.py"),
        )
        for rel, expected_sha in paths.items():
            self.assertEqual(sha256_file(bundle_dir / rel), expected_sha)

    def test_checkpoints_bundle_keeps_tree_checks_sha_and_rejects_b0(self) -> None:
        with self.assertRaisesRegex(ValueError, "B0"):
            bundler.build_checkpoints_bundle(
                registry_path=self.registry_path,
                models=["B0-v2-seed2026"],
                with_reference=False,
                dataset_id="ngctnnguyn1111/doanttnt-eval-bad",
                name="bad_b0",
                output_root=self.out_root,
                repo_root=self.repo,
            )

        res_no_ref = bundler.build_checkpoints_bundle(
            registry_path=self.registry_path,
            models=["X1-L8-lr3e-5-seed2026"],
            with_reference=False,
            dataset_id="ngctnnguyn1111/doanttnt-eval-ckpt",
            name="ckpt_no_ref",
            output_root=self.out_root,
            repo_root=self.repo,
        )
        b1 = Path(res_no_ref["bundle_dir"])
        self.assertTrue((b1 / "kaggle_outputs/run_x1/checkpoints/g-1/checkpoint.pt").is_file())
        self.assertFalse((b1 / self.report_rel).exists())

        res_with_ref = bundler.build_checkpoints_bundle(
            registry_path=self.registry_path,
            models=["X1-L8-lr3e-5-seed2026"],
            with_reference=True,
            dataset_id="ngctnnguyn1111/doanttnt-eval-dev-ckpt",
            name="ckpt_with_ref",
            output_root=self.out_root,
            repo_root=self.repo,
        )
        b2 = Path(res_with_ref["bundle_dir"])
        self.assertTrue((b2 / self.report_rel).is_file())

        # Lệch SHA checkpoint -> từ chối
        ckpt_file = self.repo / Path(*self.ckpt_rel.split("\\"))
        orig = ckpt_file.read_bytes()
        ckpt_file.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bundler.build_checkpoints_bundle(
                registry_path=self.registry_path,
                models=["X1-L8-lr3e-5-seed2026"],
                with_reference=False,
                dataset_id="ngctnnguyn1111/doanttnt-eval-ckpt",
                name="ckpt_bad_sha",
                output_root=self.out_root,
                repo_root=self.repo,
            )
        ckpt_file.write_bytes(orig)

    def test_permit_bundle_validation(self) -> None:
        bad_sha_permit = self._make_permit("dev")
        payload = json.loads(bad_sha_permit.read_text(encoding="utf-8"))
        payload["permit_sha256"] = "0" * 64
        _write_json(bad_sha_permit, payload)
        with self.assertRaisesRegex(ValueError, "permit_sha256"):
            bundler.build_permit_bundle(
                permit_path=bad_sha_permit,
                dataset_id="ngctnnguyn1111/doanttnt-eval-permit-dev",
                name="bad_permit",
                output_root=self.out_root,
            )

        test_no_lock = self._make_permit("test", include_lock=False)
        with self.assertRaisesRegex(ValueError, "lock_sha256"):
            bundler.build_permit_bundle(
                permit_path=test_no_lock,
                dataset_id="ngctnnguyn1111/doanttnt-eval-permit-test",
                name="bad_test_permit",
                output_root=self.out_root,
            )

        test_ok = self._make_permit("test", include_lock=True)
        res = bundler.build_permit_bundle(
            permit_path=test_ok,
            dataset_id="ngctnnguyn1111/doanttnt-eval-permit-test",
            name="eval_permit_test",
            output_root=self.out_root,
        )
        self.assertEqual(res["split"], "test")

    def test_kernel_embedding_machine_shape_and_verify_detects_tamper(self) -> None:
        src_res = bundler.build_source_bundle(
            output_root=self.out_root,
            repo_root=self.repo,
            commit="HEAD",
            xlsr_worktree=self.worktree_w,
            include_dev_manifest=True,
        )
        bundler.build_checkpoints_bundle(
            registry_path=self.registry_path,
            models=["X1-L8-lr3e-5-seed2026"],
            with_reference=True,
            dataset_id="ngctnnguyn1111/doanttnt-eval-dev-ckpt",
            name="eval_dev_ckpt",
            output_root=self.out_root,
            repo_root=self.repo,
        )
        permit_path = self._make_permit("dev")
        bundler.build_permit_bundle(
            permit_path=permit_path,
            dataset_id="ngctnnguyn1111/doanttnt-eval-permit-dev",
            name="eval_permit_dev",
            output_root=self.out_root,
        )

        cfg = {
            "schema_version": 1,
            "split": "dev",
            "source_dataset": "ngctnnguyn1111/doanttnt-eval-source",
            "bundle_manifest_sha256": src_res["eval_manifest_sha256"],
            "permit": {"dataset": "ngctnnguyn1111/doanttnt-eval-permit-dev", "file": permit_path.name},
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
        cfg_path = self.root / "dev_cfg.json"
        _write_json(cfg_path, cfg)

        kern_res = bundler.build_kernel_dir(config_path=cfg_path, profile="dev_x1", output_root=self.out_root)
        meta = json.loads((Path(kern_res["kernel_dir"]) / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")
        self.assertTrue(meta["is_private"])
        self.assertTrue(meta["enable_gpu"])
        self.assertFalse(meta["enable_internet"])
        self.assertEqual(
            meta["dataset_sources"],
            [
                "ngctnnguyn1111/doanttnt-eval-source",
                "ngctnnguyn1111/doanttnt-eval-permit-dev",
                "ngctnnguyn1111/doanttnt-eval-dev-ckpt",
                "ngctnnguyn1111/doanttnt-t14-packed",
                "ngctnnguyn1111/doanttnt-t14-weights",
                "ngctnnguyn1111/doanttnt-t14-offline-deps",
            ],
        )

        # Kiểm cặp 2 GPU vẫn sinh machine_shape hợp lệ; >2 GPU bị từ chối
        pair_cfg = deepcopy(cfg)
        pair_cfg["assignments"] = {"0": ["X1-L8-lr3e-5-seed2026"], "1": ["X0-seed2026"]}
        _write_json(self.root / "pair_cfg.json", pair_cfg)
        pair_res = bundler.build_kernel_dir(config_path=self.root / "pair_cfg.json", profile="pair_test", output_root=self.out_root)
        self.assertEqual(pair_res["machine_shape"], "NvidiaTeslaT4")

        three_cfg = deepcopy(cfg)
        three_cfg["assignments"] = {"0": ["a"], "1": ["b"], "2": ["c"]}
        _write_json(self.root / "three_cfg.json", three_cfg)
        with self.assertRaisesRegex(ValueError, "1 hoặc 2"):
            bundler.build_kernel_dir(config_path=self.root / "three_cfg.json", profile="three", output_root=self.out_root)

        # Verify đạt trên bộ sạch
        verified = bundler.verify_all(output_root=self.out_root)
        self.assertEqual(len(verified["bundles"]), 3)
        self.assertEqual(len(verified["kernels"]), 2)

        # Sửa 1 byte trong bundle source -> verify phải báo lỗi
        target = Path(src_res["bundle_dir"]) / "scripts" / "evaluate_full_split.py"
        orig_bytes = target.read_bytes()
        target.write_bytes(orig_bytes[:-1] + b"Z")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bundler.verify_all(output_root=self.out_root)
        target.write_bytes(orig_bytes)

        # Sửa 1 byte trong eval_runner.py đã nhúng -> verify phải báo lỗi
        runner_prepared = Path(kern_res["kernel_dir"]) / "eval_runner.py"
        runner_prepared.write_text(runner_prepared.read_text(encoding="utf-8").replace('"dev"', '"test"', 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "không khớp"):
            bundler.verify_all(output_root=self.out_root)


if __name__ == "__main__":
    unittest.main()
