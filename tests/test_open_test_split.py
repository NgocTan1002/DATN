"""TESTFIX-01: kiểm thử mở artifact test tổng hợp qua open_split_paths và đầu-cuối run_with_permit (D025/D037)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from scripts import build_model_registry as registry
from scripts import evaluate_full_split as evaluate
from src.data.packed import (
    PACKED_FORMAT_VERSION,
    PACKED_INDEX_COLUMNS,
    PACKED_PREPROCESSING_STAGE,
    PackedManifestDataset,
)
from src.models.lfcc_lcnn import build_lcnn_from_config

B0_MODEL = "B0-v2-seed2026"


def _write_synthetic_split(
    data_root: Path,
    manifest_name: str,
    artifact_name: str,
    *,
    split: str,
    rows_count: int = 4,
    waveform_samples: int = 64_000,
) -> dict[str, str]:
    """Tạo manifest CSV và packed artifact tổng hợp trong thư mục tạm."""
    data_root.mkdir(parents=True, exist_ok=True)
    manifest_path = data_root / manifest_name
    artifact_dir = data_root / artifact_name
    artifact_dir.mkdir(parents=True, exist_ok=True)

    generator = np.random.default_rng(2026)
    waveforms = (generator.standard_normal((rows_count, waveform_samples)) * 0.1).astype("<f4")
    wave_digest = hashlib.sha256()

    manifest_rows: list[dict[str, object]] = []
    index_path = artifact_dir / "index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as idx_handle:
        idx_writer = csv.DictWriter(idx_handle, fieldnames=PACKED_INDEX_COLUMNS)
        idx_writer.writeheader()
        for i in range(rows_count):
            block = waveforms[i].tobytes()
            wave_digest.update(block)
            utt_type = "bonafide" if i % 2 == 0 else "voice_conversion"
            label = 0 if utt_type == "bonafide" else 1
            file_rel = f"{split}/spk{i}/{i:05d}.wav"
            speaker_id = f"{split}-spk{i}"
            shard = "synth-00000.parquet"
            manifest_rows.append(
                {
                    "file": file_rel,
                    "speaker_id": speaker_id,
                    "split": split,
                    "utt_type": utt_type,
                    "binary_label": label,
                    "shard": shard,
                }
            )
            idx_writer.writerow(
                {
                    "artifact_index": i,
                    "source_index": i,
                    "offset_samples": waveform_samples * i,
                    "num_samples": waveform_samples,
                    "waveform_sha256": hashlib.sha256(block).hexdigest(),
                    "file": file_rel,
                    "speaker_id": speaker_id,
                    "split": split,
                    "binary_label": label,
                    "utt_type": utt_type,
                    "native_sample_rate": 16_000,
                    "shard": shard,
                }
            )

    with manifest_path.open("w", encoding="utf-8", newline="") as mf_handle:
        mf_writer = csv.DictWriter(
            mf_handle,
            fieldnames=["file", "speaker_id", "split", "utt_type", "binary_label", "shard"],
        )
        mf_writer.writeheader()
        mf_writer.writerows(manifest_rows)

    waveforms_path = artifact_dir / "waveforms.f32"
    waveforms_path.write_bytes(waveforms.tobytes())

    manifest_sha = registry.sha256_file(manifest_path)
    index_sha = registry.sha256_file(index_path)
    waveforms_sha = wave_digest.hexdigest()
    metadata = {
        "format_version": PACKED_FORMAT_VERSION,
        "preprocessing_stage": PACKED_PREPROCESSING_STAGE,
        "dtype": "float32-le",
        "target_sample_rate": 16_000,
        "crop_seed": 2026,
        "split": split,
        "artifact_count": rows_count,
        "total_samples": waveform_samples * rows_count,
        "manifest_version": "synthetic-fixture",
        "source_snapshot": "synthetic-fixture",
        "source_manifest": manifest_name,
        "source_manifest_sha256": manifest_sha,
        "index_file": "index.csv",
        "index_sha256": index_sha,
        "waveforms_file": "waveforms.f32",
        "waveforms_sha256": waveforms_sha,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return {
        "manifest_sha256": manifest_sha,
        "index_sha256": index_sha,
        "waveforms_sha256": waveforms_sha,
    }


class OpenTestSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_base = evaluate.ROOT / ".cache/testfix01/temp_tests"
        temp_base.mkdir(parents=True, exist_ok=True)
        self.temp_dir = tempfile.TemporaryDirectory(dir=temp_base)
        self.root = Path(self.temp_dir.name)
        self.data_root = self.root / "data"
        self.test_hashes = _write_synthetic_split(
            self.data_root,
            "closed_test_synth_v1.csv",
            "closed_test_synth_v1",
            split="closed_test",
            rows_count=4,
            waveform_samples=64_000,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_open_split_paths_opens_synthetic_test_artifact(self) -> None:
        manifest_path = self.data_root / "closed_test_synth_v1.csv"
        artifact_dir = self.data_root / "closed_test_synth_v1"
        rows, dataset = evaluate.open_split_paths(
            "test",
            manifest_path,
            artifact_dir,
            self.test_hashes["manifest_sha256"],
            4,
        )
        try:
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(dataset), 4)
            self.assertEqual(dataset.split, "closed_test")
        finally:
            dataset.close()

    def test_open_split_paths_dev_still_rejects_closed_test_path(self) -> None:
        manifest_path = self.data_root / "closed_test_synth_v1.csv"
        artifact_dir = self.data_root / "closed_test_synth_v1"
        with self.assertRaisesRegex(ValueError, "test"):
            evaluate.open_split_paths(
                "dev",
                manifest_path,
                artifact_dir,
                self.test_hashes["manifest_sha256"],
                4,
            )

    def test_packed_dataset_direct_open_without_allow_test_still_refused(self) -> None:
        artifact_dir = self.data_root / "closed_test_synth_v1"
        with self.assertRaisesRegex(ValueError, "allow_test=True"):
            PackedManifestDataset(artifact_dir, training=False, seed=2026, amplitude_policy="peak")

    def test_run_with_permit_end_to_end_on_synthetic_test_artifact_cpu(self) -> None:
        (self.root / "configs").mkdir(parents=True)
        shutil.copyfile(evaluate.ROOT / "configs/lfcc_lcnn.json", self.root / "configs/lfcc_lcnn.json")
        lfcc_cfg = json.loads((self.root / "configs/lfcc_lcnn.json").read_text(encoding="utf-8"))

        (self.root / "ckpt").mkdir(parents=True)
        b0_ckpt_path = self.root / "ckpt" / f"{B0_MODEL}.pt"
        torch.manual_seed(2026)
        b0_model = build_lcnn_from_config(lfcc_cfg)
        torch.save({"model": b0_model.state_dict()}, b0_ckpt_path)
        b0_ckpt_sha = registry.sha256_file(b0_ckpt_path)

        dev_hashes = _write_synthetic_split(
            self.data_root,
            "closed_dev_synth_v1.csv",
            "closed_dev_synth_v1",
            split="closed_dev",
            rows_count=4,
            waveform_samples=64_000,
        )

        config = registry.load_json(registry.CONFIG)
        config.update(
            test_gate_open=True,
            registry_path="reports/model_registry_v1.json",
            t22_report="t22.json",
            locks_dir="locks",
        )
        config["pre_test_checks"] = {k: True for k in config["pre_test_checks"]}
        config["claude_verified"] = [registry.model_id(x) for x in config["required_models"]]
        config["dev"] = {
            "manifest": "data/closed_dev_synth_v1.csv",
            "manifest_sha256": dev_hashes["manifest_sha256"],
            "artifact": "data/closed_dev_synth_v1",
            "samples": 4,
            "shards": 1,
        }
        config["test"] = {
            "manifest": "data/closed_test_synth_v1.csv",
            "manifest_sha256": self.test_hashes["manifest_sha256"],
            "artifact": "data/closed_test_synth_v1",
            "samples": 4,
        }

        entries: list[dict[str, object]] = []
        for spec in config["required_models"]:
            mid = registry.model_id(spec)
            if mid == B0_MODEL:
                ckpt_rel = f"ckpt/{B0_MODEL}.pt"
                ckpt_sha = b0_ckpt_sha
            else:
                ckpt_rel = f"ckpt/{mid}.pt"
                (self.root / ckpt_rel).write_bytes(b"unused " + mid.encode())
                ckpt_sha = registry.sha256_file(self.root / ckpt_rel)
            entries.append(
                {
                    **spec,
                    "model_id": mid,
                    "status": "present",
                    "claude_verified": True,
                    "checkpoint": ckpt_rel,
                    "checkpoint_sha256": ckpt_sha,
                    "decision_threshold": 0.5,
                    "source_report_sha256": "d" * 64,
                }
            )

        reg_path = self.root / config["registry_path"]
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        reg_obj = {
            "decision": "D032",
            "role": "official",
            "complete": True,
            "protocol_sha256": registry.protocol_sha256(config),
            "entries": entries,
        }
        reg_path.write_text(json.dumps(reg_obj), encoding="utf-8")
        config["registry_sha256"] = registry.sha256_file(reg_path)

        x1_sha = next(e["checkpoint_sha256"] for e in entries if e["model_id"] == "X1-L8-lr3e-5-seed2026")
        t22_obj = {
            "status": "complete",
            "use_test": False,
            "subset_files_sha256": evaluate.shared.SUBSET_SHA,
            "identity": {"models": {"X1-L8-lr3e-5-seed2026": {"checkpoint_sha256": x1_sha}}},
            "results": {"X1-L8-lr3e-5-seed2026": {"indicators": {"available_indicator_level": "weak"}}},
        }
        (self.root / "t22.json").write_text(json.dumps(t22_obj), encoding="utf-8")

        inv_obj = {
            "local_test_inventory": {
                "files": {
                    "manifest": {"sha256": self.test_hashes["manifest_sha256"]},
                    "index": {"sha256": self.test_hashes["index_sha256"]},
                    "waveforms": {"sha256": self.test_hashes["waveforms_sha256"]},
                }
            }
        }
        (self.root / "reports/pre_test_inventory.json").write_text(json.dumps(inv_obj), encoding="utf-8")

        permit_path = self.root / "permit_test.json"
        permit = evaluate.write_permit(config, "test", [B0_MODEL], ["original"], permit_path, self.root)
        self.assertTrue((self.root / "locks" / f"{B0_MODEL}.lock").is_file())

        output_dir = self.root / "out"
        outcome = evaluate.run_with_permit(
            permit_path,
            config,
            reg_path,
            self.data_root,
            self.root,
            "cpu",
            output_dir,
            root=self.root,
        )
        self.assertEqual(outcome["completed"], [f"{B0_MODEL}|original"])
        result_file = output_dir / f"test__{B0_MODEL}__original.json"
        self.assertTrue(result_file.is_file())
        result = json.loads(result_file.read_text(encoding="utf-8"))
        self.assertIs(result["complete"], True)
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["permit_sha256"], permit["permit_sha256"])
        self.assertEqual(result["checkpoint_sha256"], b0_ckpt_sha)


if __name__ == "__main__":
    unittest.main()
