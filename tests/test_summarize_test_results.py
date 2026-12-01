"""Kiểm thử scripts/summarize_test_results.py bằng dữ liệu giả nhỏ trong thư mục tạm."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest
from typing import Any

from scripts import summarize_test_results as summ
from scripts.evaluate_full_split import permit_digest, summarize
from src.metrics.bootstrap import fast_eer

BOOTSTRAP_CFG = {"n_resamples": 1000, "seed": 2026, "confidence": 0.95}
SEEDS = (2026, 2027, 2028)

SPECS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("permit_test_v1_b0", "D032", "B0-v2", ("original", "roundtrip_40k", "lowpass_7k", "lowpass_4k")),
    ("permit_test_v1_xlsr", "D032", "X0", ("original",)),
    ("permit_test_v1_xlsr", "D032", "X1", ("original", "roundtrip_40k", "lowpass_7k", "lowpass_4k")),
    ("permit_test_x1r", "D035", "X1R", ("lowpass_7k",)),
    ("permit_test_scale2_b0", "D036", "B0-v2-scale2", ("original",)),
    ("permit_test_scale2_xlsr", "D036", "X1-scale2", ("original",)),
)


def _model_id(family: str, seed: int) -> str:
    if family == "B0-v2-scale2":
        return f"scale2-B0-v2-seed{seed}"
    if family == "X1-scale2":
        return f"scale2-X1-L8-lr3e-5-seed{seed}"
    if family == "X1":
        return f"X1-L8-lr3e-5-seed{seed}"
    if family == "X1R":
        return f"X1-L8-lr3e-5-lp7k-seed{seed}"
    return f"{family}-seed{seed}"


def _base_records(score_pattern: list[float]) -> list[dict[str, Any]]:
    # 12 mẫu: 6 bonafide (3 speaker), 6 spoof (2 VC, 2 AP, 2 replay; 3 speaker)
    utt_types = [
        "bonafide", "bonafide", "bonafide", "bonafide", "bonafide", "bonafide",
        "voice_conversion", "voice_conversion", "adversarial_attack", "adversarial_attack", "replay", "replay",
    ]
    speakers = ["spk_b0", "spk_b0", "spk_b1", "spk_b1", "spk_b2", "spk_b2", "spk_s0", "spk_s0", "spk_s1", "spk_s1", "spk_s2", "spk_s2"]
    records: list[dict[str, Any]] = []
    for i, (utt, spk, sc) in enumerate(zip(utt_types, speakers, score_pattern, strict=True)):
        label = 0 if utt == "bonafide" else 1
        records.append(
            {
                "file": f"test/{utt}/sample_{i:02d}.wav",
                "label": label,
                "raw_logit": float(sc * 4.0 - 2.0),
                "score": float(sc),
                "speaker_id": spk,
                "utt_type": utt,
            }
        )
    return records


def _scores_for(family: str, seed: int, condition: str) -> list[float]:
    # Tạo score sao cho:
    # - B0-v2 có EER cao (bonafide bị score cao hơn, spoof bị thấp hơn)
    # - X0 trung bình
    # - X1 thấp hơn B0-v2 và X0; X1-scale2 còn thấp hơn X1 (nhưng seed khác nhau tạo biến thiên EER rõ để kiểm TB±SD)
    # - X1R lowpass_7k nằm giữa X1 original và X1 lowpass_7k
    shift = {2026: 0.0, 2027: 0.03, 2028: -0.02}[seed]
    if family == "B0-v2" and condition == "original":
        bon = [0.65 + shift, 0.55, 0.45, 0.30, 0.20, 0.15]
        spf = [0.40 - shift, 0.50, 0.60, 0.70, 0.80, 0.85]
    elif family == "B0-v2" and condition == "roundtrip_40k":
        bon = [0.80 + shift, 0.75, 0.65, 0.45, 0.30, 0.20]
        spf = [0.40 - shift, 0.50, 0.60, 0.70, 0.80, 0.85]
    elif family == "B0-v2" and condition == "lowpass_7k":
        bon = [0.70 + shift, 0.60, 0.50, 0.35, 0.25, 0.15]
        spf = [0.35 - shift, 0.45, 0.55, 0.65, 0.75, 0.85]
    elif family == "B0-v2" and condition == "lowpass_4k":
        bon = [0.85 + shift, 0.75, 0.65, 0.55, 0.45, 0.35]
        spf = [0.30 - shift, 0.40, 0.50, 0.60, 0.70, 0.80]
    elif family == "B0-v2-scale2":
        bon = [0.60 + shift, 0.50, 0.40, 0.25, 0.15, 0.10]
        spf = [0.45 - shift, 0.55, 0.65, 0.75, 0.85, 0.90]
    elif family == "X0":
        bon = [0.52 + shift, 0.42, 0.32, 0.22, 0.12, 0.08]
        spf = [0.48 - shift, 0.58, 0.68, 0.78, 0.88, 0.92]
    elif family == "X1" and condition == "original":
        bon = [0.68 + shift, 0.74 if seed == 2027 else 0.22, 0.18, 0.12, 0.08, 0.05]
        spf = [0.62 - shift, 0.72, 0.82, 0.88, 0.92, 0.96]
    elif family == "X1" and condition == "roundtrip_40k":
        bon = [0.35 + shift, 0.24, 0.19, 0.12, 0.08, 0.05]
        spf = [0.62 - shift, 0.72, 0.82, 0.88, 0.92, 0.96]
    elif family == "X1" and condition == "lowpass_7k":
        bon = [0.45 + shift, 0.35, 0.25, 0.18, 0.12, 0.08]
        spf = [0.55 - shift, 0.65, 0.75, 0.82, 0.88, 0.92]
    elif family == "X1" and condition == "lowpass_4k":
        bon = [0.55 + shift, 0.45, 0.35, 0.25, 0.18, 0.10]
        spf = [0.45 - shift, 0.55, 0.65, 0.75, 0.85, 0.90]
    elif family == "X1R":
        bon = [0.38 + shift, 0.28, 0.20, 0.14, 0.09, 0.06]
        spf = [0.58 - shift, 0.68, 0.78, 0.85, 0.90, 0.94]
    elif family == "X1-scale2":
        bon = [0.22 + shift, 0.16, 0.12, 0.08, 0.05, 0.03]
        spf = [0.72 - shift, 0.80, 0.86, 0.91, 0.95, 0.98]
    else:
        raise AssertionError(f"Unexpected spec: {(family, condition)}")
    return bon + spf


def _build_fixture(root: Path) -> dict[str, Any]:
    scoring_root = root / "test_scoring"
    permits_dir = root / "test_permits"
    registries_dir = root / "registries"
    config_path = root / "test_evaluation.json"
    permits_dir.mkdir(parents=True, exist_ok=True)
    registries_dir.mkdir(parents=True, exist_ok=True)

    config_path.write_text(json.dumps({"bootstrap": BOOTSTRAP_CFG}), encoding="utf-8")

    reg_entries_by_decision: dict[str, list[dict[str, Any]]] = {"D032": [], "D035": [], "D036": []}
    permit_models: dict[str, list[dict[str, Any]]] = {}
    permit_decisions: dict[str, str] = {}

    for permit_name, decision, family, conditions in SPECS:
        permit_decisions[permit_name] = decision
        for seed in SEEDS:
            mid = _model_id(family, seed)
            ckpt_sha = f"{mid}-ckpt-sha".ljust(64, "0")[:64]
            dev_eer = 0.08 if "B0" in family else (0.04 if family == "X0" else 0.01)
            entry = {
                "model_id": mid,
                "family": family,
                "training_seed": seed,
                "checkpoint_sha256": ckpt_sha,
                "decision_threshold": 0.5,
                "dev_eer": dev_eer,
                "status": "present",
                "claude_verified": True,
            }
            reg_entries_by_decision[decision].append(entry)
            permit_models.setdefault(permit_name, []).append(
                {
                    "model_id": mid,
                    "family": family,
                    "checkpoint": f"checkpoints/{mid}.pt",
                    "checkpoint_sha256": ckpt_sha,
                    "conditions": list(conditions),
                }
            )

    registry_paths: list[Path] = []
    for decision, entries in reg_entries_by_decision.items():
        rpath = registries_dir / f"registry_{decision}.json"
        rpath.write_text(json.dumps({"complete": True, "decision": decision, "entries": entries}), encoding="utf-8")
        registry_paths.append(rpath)

    for permit_name, models in permit_models.items():
        permit_obj: dict[str, Any] = {
            "schema_version": 1,
            "split": "test",
            "decision": permit_decisions[permit_name],
            "models": models,
            "artifacts": {"samples": 12},
        }
        permit_obj["permit_sha256"] = permit_digest(permit_obj)
        (permits_dir / f"{permit_name}.json").write_text(json.dumps(permit_obj), encoding="utf-8")

        pdir = scoring_root / permit_name
        pdir.mkdir(parents=True, exist_ok=True)
        for m in models:
            mid = m["model_id"]
            family = m["family"]
            seed = int(mid.split("-seed")[-1])
            is_cpu = family in summ.CPU_FAMILIES
            for cond in m["conditions"]:
                records = _base_records(_scores_for(family, seed, cond))
                metrics = summarize(records, 0.5)
                result_obj = {
                    "schema_version": 1,
                    "complete": True,
                    "permit_sha256": permit_obj["permit_sha256"],
                    "split": "test",
                    "decision": permit_obj["decision"],
                    "model_id": mid,
                    "condition": cond,
                    "device": "cpu" if is_cpu else "cuda",
                    "gpu_name": None if is_cpu else "Tesla T4",
                    "tf32": {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": is_cpu},
                    "checkpoint_sha256": m["checkpoint_sha256"],
                    "records": records,
                    "metrics": metrics,
                    "samples": len(records),
                }
                (pdir / f"test__{mid}__{cond}.json").write_text(json.dumps(result_obj), encoding="utf-8")

    return {
        "scoring_root": scoring_root,
        "permits_dir": permits_dir,
        "registry_paths": registry_paths,
        "config_path": config_path,
    }


class SummarizeTestResultsTests(unittest.TestCase):
    def test_valid_36_runs_summary_and_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_fixture(root)
            report = summ.summarize_test_results(
                fx["scoring_root"],
                permits_dir=fx["permits_dir"],
                registry_paths=fx["registry_paths"],
                config_path=fx["config_path"],
                expected_samples=12,
                expected_shards=4,
                expected_runs=36,
            )
            self.assertEqual(report["run_count"], 36)
            self.assertEqual(report["model_count"], 18)
            self.assertEqual(len(report["group_summaries"]), 12)
            self.assertEqual(len(report["system_bootstrap_ci"]), 6)
            self.assertEqual(len(report["paired_comparisons"]), 18)
            self.assertEqual(len(report["paired_group_summaries"]), 6)
            self.assertEqual(set(report["band_limit_descriptive"]["families"]), {"B0-v2", "X1"})

            # Kiểm hướng hiệu paired đúng dấu: EER(a) - EER(b)
            by_cmp = {item["comparison_id"]: item for item in report["paired_comparisons"]}
            b0_vs_x1 = by_cmp["D032__B0-v2_original_minus_X1_original__seed2026"]
            self.assertGreater(b0_vs_x1["paired_eer_difference"]["estimate"], 0.0)
            self.assertEqual(b0_vs_x1["difference_direction"], "EER(a)-EER(b)")

            x1_vs_s2 = by_cmp["D036__X1_original_minus_X1-scale2_original__seed2026"]
            self.assertGreater(x1_vs_s2["paired_eer_difference"]["estimate"], 0.0)

            # Kiểm TB ± SD mẫu qua 3 seed khớp statistics.mean/stdev
            x1_orig_runs = [r["eer"] for r in report["runs"] if r["family"] == "X1" and r["condition"] == "original"]
            x1_orig_grp = next(g for g in report["group_summaries"] if g["family"] == "X1" and g["condition"] == "original")
            self.assertAlmostEqual(x1_orig_grp["eer_mean"], statistics.mean(x1_orig_runs), places=12)
            self.assertAlmostEqual(x1_orig_grp["eer_sd"], statistics.stdev(x1_orig_runs), places=12)

            b0_paired_diffs = [
                by_cmp[f"D032__B0-v2_original_minus_X1_original__seed{s}"]["paired_eer_difference"]["estimate"]
                for s in SEEDS
            ]
            b0_paired_grp = next(g for g in report["paired_group_summaries"] if g["group"] == "B0-v2_original_minus_X1_original")
            self.assertAlmostEqual(b0_paired_grp["mean_difference"], statistics.mean(b0_paired_diffs), places=12)
            self.assertAlmostEqual(b0_paired_grp["sd_difference"], statistics.stdev(b0_paired_diffs), places=12)

            # Kiểm fast_eer khớp metrics.eer trên từng lượt
            for run in report["runs"]:
                self.assertLessEqual(run["eer_abs_diff"], 1e-9)

            # Kiểm CLI xuất JSON/MD
            out_json = root / "out/test_results_v1.json"
            out_md = root / "out/test_results_v1.md"
            md_text = summ.render_markdown(report)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md_text, encoding="utf-8")
            summ.atomic_json(out_json, report)
            self.assertTrue(out_json.is_file() and out_md.is_file())
            self.assertIn(summ.BAND_LIMIT_NOTE, md_text)
            self.assertIn("không hiệu chỉnh đa so sánh", md_text)
            self.assertIn("replay", md_text.lower())

    def test_main_prints_expected_summary_and_rejects_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_fixture(root)
            # Chạy main qua mock EXPECTED_SAMPLES/SHARDS=12/4 bằng helper hoặc monkeypatch nhỏ trong test
            orig_samples, orig_shards = summ.EXPECTED_SAMPLES, summ.EXPECTED_SHARDS
            summ.EXPECTED_SAMPLES, summ.EXPECTED_SHARDS = 12, 4
            try:
                old_argv = sys.argv
                out_json = root / "cli.json"
                out_md = root / "cli.md"
                sys.argv = [
                    "summarize_test_results.py",
                    "--root", str(fx["scoring_root"]),
                    "--permits-dir", str(fx["permits_dir"]),
                    "--config", str(fx["config_path"]),
                    "--registries", *[str(p) for p in fx["registry_paths"]],
                    "--output-json", str(out_json),
                    "--output-md", str(out_md),
                ]
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = summ.main()
                self.assertEqual(code, 0)
                self.assertIn("36 lượt, 18 phép ghép cặp", buf.getvalue())
            finally:
                sys.argv = old_argv
                summ.EXPECTED_SAMPLES, summ.EXPECTED_SHARDS = orig_samples, orig_shards

    def test_validation_rejects_every_step3b_violation(self) -> None:
        target_rel = Path("permit_test_v1_xlsr/test__X1-L8-lr3e-5-seed2026__original.json")
        cases = (
            "complete_false",
            "wrong_samples",
            "wrong_permit_sha",
            "tampered_permit_file",
            "wrong_checkpoint_sha",
            "tf32_true",
            "missing_run",
            "file_order_mismatch",
        )
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fx = _build_fixture(root)
                target = fx["scoring_root"] / target_rel
                if case == "missing_run":
                    target.unlink()
                elif case == "tampered_permit_file":
                    pfile = fx["permits_dir"] / "permit_test_v1_xlsr.json"
                    pdata = json.loads(pfile.read_text(encoding="utf-8"))
                    pdata["permit_sha256"] = "0" * 64
                    pfile.write_text(json.dumps(pdata), encoding="utf-8")
                else:
                    data = json.loads(target.read_text(encoding="utf-8"))
                    if case == "complete_false":
                        data["complete"] = False
                    elif case == "wrong_samples":
                        data["samples"] = 11
                    elif case == "wrong_permit_sha":
                        data["permit_sha256"] = "f" * 64
                    elif case == "wrong_checkpoint_sha":
                        data["checkpoint_sha256"] = "e" * 64
                    elif case == "tf32_true":
                        data["tf32"]["cudnn_allow_tf32"] = True
                    elif case == "file_order_mismatch":
                        data["records"][0], data["records"][1] = data["records"][1], data["records"][0]
                        data["metrics"]["eer"] = fast_eer(
                            [r["label"] for r in data["records"]],
                            [r["score"] for r in data["records"]],
                        )[0]
                    target.write_text(json.dumps(data), encoding="utf-8")

                with self.assertRaises(ValueError):
                    summ.summarize_test_results(
                        fx["scoring_root"],
                        permits_dir=fx["permits_dir"],
                        registry_paths=fx["registry_paths"],
                        config_path=fx["config_path"],
                        expected_samples=12,
                        expected_shards=4,
                        expected_runs=36,
                    )


if __name__ == "__main__":
    unittest.main()
