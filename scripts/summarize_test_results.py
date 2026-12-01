"""Tổng hợp kết quả test-full 36 lượt và bootstrap ghép cặp (D032, D035, D036)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_model_registry import atomic_json, load_json, require, sha256_file, utc
from scripts.evaluate_full_split import permit_digest
from src.metrics.bootstrap import fast_eer, paired_speaker_bootstrap, speaker_bootstrap

DEFAULT_ROOT = ROOT / "reports/test_scoring"
DEFAULT_PERMITS_DIR = ROOT / "reports/test_permits"
DEFAULT_CONFIG = ROOT / "configs/test_evaluation.json"
DEFAULT_REGISTRIES: tuple[Path, ...] = (
    ROOT / "reports/model_registry_v1.json",
    ROOT / "reports/model_registry_x1r.json",
    ROOT / "reports/model_registry_scale2.json",
)
DEFAULT_OUTPUT_JSON = ROOT / "reports/test_results_v1.json"
DEFAULT_OUTPUT_MD = ROOT / "reports/test_results_v1.md"

EXPECTED_SAMPLES = 30698
EXPECTED_SHARDS = 162
EXPECTED_RUNS = 36
EXPECTED_BOOTSTRAP: dict[str, Any] = {"n_resamples": 1000, "seed": 2026, "confidence": 0.95}

CPU_FAMILIES = frozenset({"B0-v2", "B0-v2-scale2"})
CUDA_T4_FAMILIES = frozenset({"X0", "X1", "X1R", "X1-scale2"})
FAMILY_ORDER: tuple[str, ...] = ("B0-v2", "X0", "X1", "X1R", "B0-v2-scale2", "X1-scale2")
CONDITION_ORDER: tuple[str, ...] = ("original", "roundtrip_40k", "lowpass_7k", "lowpass_4k")
SYSTEM_CI_SPECS: tuple[tuple[str, str], ...] = (
    ("B0-v2", "original"),
    ("X0", "original"),
    ("X1", "original"),
    ("X1R", "lowpass_7k"),
    ("B0-v2-scale2", "original"),
    ("X1-scale2", "original"),
)
PAIRED_SPECS: tuple[tuple[str, str, tuple[str, str], tuple[str, str]], ...] = (
    ("D032", "B0-v2_original_minus_X1_original", ("B0-v2", "original"), ("X1", "original")),
    ("D032", "X0_original_minus_X1_original", ("X0", "original"), ("X1", "original")),
    ("D035", "X1R_lowpass_7k_minus_X1_original", ("X1R", "lowpass_7k"), ("X1", "original")),
    ("D035", "X1R_lowpass_7k_minus_X1_lowpass_7k", ("X1R", "lowpass_7k"), ("X1", "lowpass_7k")),
    ("D036", "B0-v2_original_minus_B0-v2-scale2_original", ("B0-v2", "original"), ("B0-v2-scale2", "original")),
    ("D036", "X1_original_minus_X1-scale2_original", ("X1", "original"), ("X1-scale2", "original")),
)
BAND_LIMIT_FAMILIES: tuple[str, ...] = ("B0-v2", "X1")
BAND_LIMIT_NOTE = "test-full, chỉ mô tả, không dùng để đổi mô hình/threshold/giao thức (D031, D032 mục 6)"


def _relpath(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _family_rank(family: str) -> int:
    return FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER)


def _condition_rank(condition: str) -> int:
    return CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER)


def _load_registries(registry_paths: Sequence[Path]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    by_model_id: dict[str, dict[str, Any]] = {}
    registry_meta: list[dict[str, Any]] = []
    for path in registry_paths:
        require(path.is_file(), f"Thiếu file registry: {path}")
        payload = load_json(path)
        require(payload.get("complete") is True, f"Registry chưa hoàn tất: {path.name}")
        entries = payload.get("entries")
        require(isinstance(entries, list) and bool(entries), f"Registry rỗng hoặc sai cấu trúc: {path.name}")
        for entry in entries:
            mid = entry["model_id"]
            require(mid not in by_model_id, f"Trùng model_id giữa các registry: {mid}")
            by_model_id[mid] = entry
        registry_meta.append({"path": _relpath(path), "sha256": sha256_file(path), "decision": payload.get("decision")})
    return by_model_id, registry_meta


def _validate_bootstrap_config(config_path: Path) -> dict[str, Any]:
    require(config_path.is_file(), f"Thiếu file cấu hình đánh giá: {config_path}")
    config = load_json(config_path)
    bootstrap = config.get("bootstrap")
    require(isinstance(bootstrap, dict), "Thiếu khối bootstrap trong cấu hình.")
    require(
        bootstrap.get("n_resamples") == EXPECTED_BOOTSTRAP["n_resamples"]
        and bootstrap.get("seed") == EXPECTED_BOOTSTRAP["seed"]
        and bootstrap.get("confidence") == EXPECTED_BOOTSTRAP["confidence"],
        f"Tham số bootstrap phải là n_resamples=1000, seed=2026, confidence=0.95; nhận được: {bootstrap}",
    )
    return {
        "n_resamples": int(bootstrap["n_resamples"]),
        "seed": int(bootstrap["seed"]),
        "confidence": float(bootstrap["confidence"]),
    }


def _validate_device(family: str, payload: dict[str, Any], filename: str) -> None:
    device = payload.get("device")
    if family in CPU_FAMILIES:
        require(device == "cpu", f"Lượt B0 {filename} phải chạy trên device='cpu', nhận được: {device!r}")
        return
    require(family in CUDA_T4_FAMILIES, f"Họ mô hình không hỗ trợ trong {filename}: {family}")
    require(device == "cuda", f"Lượt XLS-R {filename} phải chạy trên device='cuda', nhận được: {device!r}")
    gpu_name = str(payload.get("gpu_name") or "")
    require("T4" in gpu_name, f"Lượt XLS-R {filename} phải chạy trên GPU chứa 'T4', nhận được: {gpu_name!r}")
    tf32 = payload.get("tf32")
    require(
        isinstance(tf32, dict) and bool(tf32) and all(value is False for value in tf32.values()),
        f"Lượt XLS-R {filename} phải tắt toàn bộ cờ tf32 (False), nhận được: {tf32!r}",
    )


def _mean_and_sd(values: Sequence[float]) -> tuple[float, float]:
    require(len(values) >= 2, "Cần ít nhất 2 seed để tính TB và SD mẫu.")
    return float(statistics.mean(values)), float(statistics.stdev(values))


def _load_and_validate_runs(
    scoring_root: Path,
    permits_dir: Path,
    registry_by_id: dict[str, dict[str, Any]],
    *,
    expected_samples: int,
    expected_runs: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[int], list[str]]:
    require(scoring_root.is_dir(), f"Không tìm thấy thư mục kết quả chấm test: {scoring_root}")
    require(permits_dir.is_dir(), f"Không tìm thấy thư mục cấp phép test: {permits_dir}")
    permit_files = sorted(permits_dir.glob("permit_test_*.json"))
    require(bool(permit_files), f"Không tìm thấy file cấp phép permit_test_*.json trong {permits_dir}")

    permit_meta: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    ref_files: list[str] | None = None
    ref_labels: list[int] | None = None
    ref_speakers: list[str] | None = None

    for permit_path in permit_files:
        permit = load_json(permit_path)
        require(isinstance(permit, dict) and permit.get("split") == "test", f"Cấp phép không hợp lệ cho split test: {permit_path.name}")
        recomputed_permit_sha = permit_digest(permit)
        require(
            isinstance(permit.get("permit_sha256"), str) and permit["permit_sha256"] == recomputed_permit_sha,
            f"permit_sha256 trong {permit_path.name} không khớp permit_digest tính lại.",
        )
        permit_sha = permit["permit_sha256"]
        permit_meta.append(
            {
                "path": _relpath(permit_path),
                "sha256": sha256_file(permit_path),
                "permit_sha256": permit_sha,
                "decision": permit.get("decision"),
            }
        )

        scoring_dir = scoring_root / permit_path.stem
        require(scoring_dir.is_dir(), f"Thiếu thư mục kết quả cho cấp phép {permit_path.stem}: {scoring_dir}")

        expected_pairs: dict[tuple[str, str], dict[str, Any]] = {}
        for model_spec in permit.get("models", []):
            mid = model_spec["model_id"]
            require(mid in registry_by_id, f"Mô hình {mid} trong {permit_path.name} không có trong registry.")
            reg_entry = registry_by_id[mid]
            require(
                model_spec.get("checkpoint_sha256") == reg_entry["checkpoint_sha256"],
                f"checkpoint_sha256 trong {permit_path.name} lệch registry cho {mid}.",
            )
            for condition in model_spec.get("conditions", []):
                pair = (mid, condition)
                require(pair not in expected_pairs, f"Cấp phép {permit_path.name} lặp cặp {pair}.")
                expected_pairs[pair] = reg_entry

        found_files = sorted(scoring_dir.glob("test__*.json"))
        found_by_pair: dict[tuple[str, str], Path] = {}
        for json_path in found_files:
            payload = load_json(json_path)
            pair = (str(payload.get("model_id", "")), str(payload.get("condition", "")))
            require(pair in expected_pairs, f"File {json_path.name} không thuộc cặp (model_id, condition) của {permit_path.name}.")
            require(pair not in found_by_pair, f"Trùng cặp {pair} trong thư mục {scoring_dir.name}.")
            found_by_pair[pair] = json_path

        missing_pairs = sorted(set(expected_pairs) - set(found_by_pair))
        require(not missing_pairs, f"Thiếu lượt chấm test trong {scoring_dir.name}: {missing_pairs}")

        for pair in sorted(expected_pairs):
            mid, condition = pair
            require(pair not in seen_pairs, f"Trùng cặp (model_id, condition) giữa các thư mục: {pair}")
            seen_pairs.add(pair)

            json_path = found_by_pair[pair]
            reg_entry = expected_pairs[pair]
            payload = load_json(json_path)
            require(payload.get("complete") is True, f"Lượt {json_path.name} chưa hoàn tất (complete != True).")
            require(payload.get("split") == "test", f"Lượt {json_path.name} không phải split='test'.")
            require(
                payload.get("permit_sha256") == permit_sha,
                f"permit_sha256 trong {json_path.name} không khớp {permit_path.name}.",
            )
            require(
                payload.get("checkpoint_sha256") == reg_entry["checkpoint_sha256"],
                f"checkpoint_sha256 trong {json_path.name} không khớp registry cho {mid}.",
            )
            _validate_device(reg_entry["family"], payload, json_path.name)

            records = payload.get("records")
            require(
                payload.get("samples") == expected_samples
                and isinstance(records, list)
                and len(records) == expected_samples,
                f"Số mẫu trong {json_path.name} không đúng {expected_samples} (samples={payload.get('samples')}).",
            )

            files = [str(r["file"]) for r in records]
            require(len(set(files)) == len(files), f"Danh sách file trong {json_path.name} có phần tử trùng.")
            labels = [int(r["label"]) for r in records]
            speakers = [str(r["speaker_id"]) for r in records]
            scores = [float(r["score"]) for r in records]
            require(
                all((str(r["utt_type"]) == "bonafide") == (int(r["label"]) == 0) for r in records),
                f"Nhãn bonafide không khớp label=0 trong {json_path.name}.",
            )

            if ref_files is None:
                ref_files = files
                ref_labels = labels
                ref_speakers = speakers
            else:
                require(
                    files == ref_files and labels == ref_labels and speakers == ref_speakers,
                    f"Danh sách file, thứ tự, nhãn hoặc speaker_id trong {json_path.name} lệch với lượt tham chiếu.",
                )

            metrics = payload.get("metrics")
            require(isinstance(metrics, dict) and metrics.get("samples") == expected_samples, f"Thiếu hoặc sai metrics trong {json_path.name}.")
            recomputed_eer, _ = fast_eer(labels, scores)
            reported_eer = float(metrics["eer"])
            eer_abs_diff = abs(recomputed_eer - reported_eer)
            require(
                eer_abs_diff <= 1e-9,
                f"EER tính lại từ records lệch metrics.eer trong {json_path.name}: |{recomputed_eer} - {reported_eer}| = {eer_abs_diff}",
            )

            runs.append(
                {
                    "model_id": mid,
                    "family": reg_entry["family"],
                    "training_seed": int(reg_entry["training_seed"]),
                    "condition": condition,
                    "permit_file": permit_path.name,
                    "input_path": _relpath(json_path),
                    "input_sha256": sha256_file(json_path),
                    "dev_eer": float(reg_entry["dev_eer"]),
                    "decision_threshold": float(metrics["decision_threshold"]),
                    "eer": reported_eer,
                    "recomputed_eer": float(recomputed_eer),
                    "eer_abs_diff": float(eer_abs_diff),
                    "fpr": float(metrics["fpr"]),
                    "fnr": float(metrics["fnr"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "roc_auc": float(metrics["roc_auc"]),
                    "confusion": dict(metrics["confusion"]),
                    "per_attack_eer": dict(metrics["per_attack_eer"]),
                    "device": payload.get("device"),
                    "gpu_name": payload.get("gpu_name"),
                    "tf32": payload.get("tf32"),
                    "_scores": scores,
                }
            )

    if expected_runs is not None:
        require(len(runs) == expected_runs, f"Tổng số lượt hợp lệ phải là {expected_runs}, nhận được {len(runs)}.")
    require(ref_files is not None and ref_labels is not None and ref_speakers is not None, "Không có lượt nào được nạp.")

    runs.sort(key=lambda item: (_family_rank(item["family"]), item["training_seed"], _condition_rank(item["condition"])))
    return runs, permit_meta, ref_files, ref_labels, ref_speakers


def _compute_group_summaries(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault((run["family"], run["condition"]), []).append(run)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda pair: (_family_rank(pair[0]), _condition_rank(pair[1]))):
        family, condition = key
        items = sorted(grouped[key], key=lambda item: item["training_seed"])
        seeds = [item["training_seed"] for item in items]
        eer_mean, eer_sd = _mean_and_sd([item["eer"] for item in items])
        dev_mean, dev_sd = _mean_and_sd([item["dev_eer"] for item in items])
        auc_mean, auc_sd = _mean_and_sd([item["roc_auc"] for item in items])
        f1_mean, f1_sd = _mean_and_sd([item["macro_f1"] for item in items])
        fpr_mean, fpr_sd = _mean_and_sd([item["fpr"] for item in items])
        fnr_mean, fnr_sd = _mean_and_sd([item["fnr"] for item in items])
        summaries.append(
            {
                "family": family,
                "condition": condition,
                "seeds": seeds,
                "eer_by_seed": {str(item["training_seed"]): item["eer"] for item in items},
                "eer_mean": eer_mean,
                "eer_sd": eer_sd,
                "dev_eer_mean": dev_mean,
                "dev_eer_sd": dev_sd,
                "roc_auc_mean": auc_mean,
                "roc_auc_sd": auc_sd,
                "macro_f1_mean": f1_mean,
                "macro_f1_sd": f1_sd,
                "fpr_mean": fpr_mean,
                "fpr_sd": fpr_sd,
                "fnr_mean": fnr_mean,
                "fnr_sd": fnr_sd,
            }
        )
    return summaries


def _compute_system_bootstrap(
    by_key: dict[tuple[str, int, str], dict[str, Any]],
    labels: Sequence[int],
    speakers: Sequence[str],
    bootstrap_params: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for family, condition in SYSTEM_CI_SPECS:
        seeds = sorted(seed for (fam, seed, cond) in by_key if fam == family and cond == condition)
        require(bool(seeds), f"Thiếu dữ liệu cho hệ thống ({family}, {condition}) khi tính speaker_bootstrap.")
        by_seed: dict[str, Any] = {}
        for seed in seeds:
            run = by_key[(family, seed, condition)]
            ci = speaker_bootstrap(labels, run["_scores"], speakers, **bootstrap_params)
            by_seed[str(seed)] = {"model_id": run["model_id"], **asdict(ci)}
        result[f"{family}__{condition}"] = {
            "family": family,
            "condition": condition,
            "by_seed": by_seed,
        }
    return result


def _compute_paired_comparisons(
    by_key: dict[tuple[str, int, str], dict[str, Any]],
    labels: Sequence[int],
    speakers: Sequence[str],
    bootstrap_params: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparisons: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []

    for decision, group_name, (fam_a, cond_a), (fam_b, cond_b) in PAIRED_SPECS:
        seeds_a = sorted(seed for (fam, seed, cond) in by_key if fam == fam_a and cond == cond_a)
        seeds_b = sorted(seed for (fam, seed, cond) in by_key if fam == fam_b and cond == cond_b)
        require(seeds_a == seeds_b and bool(seeds_a), f"Thiếu hoặc lệch seed cho cặp {group_name}: {seeds_a} vs {seeds_b}")
        diffs: list[float] = []
        for seed in seeds_a:
            run_a = by_key[(fam_a, seed, cond_a)]
            run_b = by_key[(fam_b, seed, cond_b)]
            paired = paired_speaker_bootstrap(labels, run_a["_scores"], run_b["_scores"], speakers, **bootstrap_params)
            paired_dict = asdict(paired)
            diffs.append(float(paired_dict["estimate"]))
            comparisons.append(
                {
                    "decision": decision,
                    "group": group_name,
                    "comparison_id": f"{decision}__{group_name}__seed{seed}",
                    "training_seed": seed,
                    "difference_direction": "EER(a)-EER(b)",
                    "a": {"model_id": run_a["model_id"], "family": fam_a, "condition": cond_a, "eer": run_a["eer"]},
                    "b": {"model_id": run_b["model_id"], "family": fam_b, "condition": cond_b, "eer": run_b["eer"]},
                    "paired_eer_difference": paired_dict,
                }
            )
        mean_diff, sd_diff = _mean_and_sd(diffs)
        group_summaries.append(
            {
                "decision": decision,
                "group": group_name,
                "difference_direction": "EER(a)-EER(b)",
                "a": {"family": fam_a, "condition": cond_a},
                "b": {"family": fam_b, "condition": cond_b},
                "seeds": seeds_a,
                "differences_by_seed": {str(seed): diff for seed, diff in zip(seeds_a, diffs, strict=True)},
                "mean_difference": mean_diff,
                "sd_difference": sd_diff,
            }
        )
    return comparisons, group_summaries


def _compute_band_limit_descriptive(by_key: dict[tuple[str, int, str], dict[str, Any]]) -> dict[str, Any]:
    families_out: dict[str, Any] = {}
    for family in BAND_LIMIT_FAMILIES:
        seeds = sorted({seed for (fam, seed, _) in by_key if fam == family})
        require(bool(seeds), f"Thiếu dữ liệu band-limit cho họ {family}.")
        by_seed: dict[str, Any] = {}
        delta_fprs: list[float] = []
        vc_ratios: list[float] = []
        ap_ratios: list[float] = []
        for seed in seeds:
            cond_runs = {cond: by_key[(family, seed, cond)] for cond in CONDITION_ORDER}
            orig = cond_runs["original"]
            rt40k = cond_runs["roundtrip_40k"]
            lp7k = cond_runs["lowpass_7k"]

            delta_fpr_pp = 100.0 * (rt40k["fpr"] - orig["fpr"])
            vc_orig = float(orig["per_attack_eer"]["voice_conversion"]["eer"])
            vc_lp7k = float(lp7k["per_attack_eer"]["voice_conversion"]["eer"])
            ap_orig = float(orig["per_attack_eer"]["adversarial_attack"]["eer"])
            ap_lp7k = float(lp7k["per_attack_eer"]["adversarial_attack"]["eer"])

            vc_ratio = (vc_lp7k / vc_orig) if vc_orig > 0.0 else None
            ap_ratio = (ap_lp7k / ap_orig) if ap_orig > 0.0 else None

            delta_fprs.append(delta_fpr_pp)
            if vc_ratio is not None:
                vc_ratios.append(vc_ratio)
            if ap_ratio is not None:
                ap_ratios.append(ap_ratio)

            by_seed[str(seed)] = {
                "model_id": orig["model_id"],
                "eer_by_condition": {cond: cond_runs[cond]["eer"] for cond in CONDITION_ORDER},
                "bonafide_fpr_original": orig["fpr"],
                "bonafide_fpr_roundtrip_40k": rt40k["fpr"],
                "delta_fpr_bonafide_pp": delta_fpr_pp,
                "vc_eer_original": vc_orig,
                "vc_eer_lowpass_7k": vc_lp7k,
                "vc_eer_ratio_lowpass_7k_over_original": vc_ratio,
                "ap_eer_original": ap_orig,
                "ap_eer_lowpass_7k": ap_lp7k,
                "ap_eer_ratio_lowpass_7k_over_original": ap_ratio,
            }

        delta_mean, delta_sd = _mean_and_sd(delta_fprs)
        summary: dict[str, Any] = {
            "delta_fpr_bonafide_pp_mean": delta_mean,
            "delta_fpr_bonafide_pp_sd": delta_sd,
        }
        if len(vc_ratios) == len(seeds):
            summary["vc_eer_ratio_mean"], summary["vc_eer_ratio_sd"] = _mean_and_sd(vc_ratios)
        else:
            summary["vc_eer_ratio_mean"], summary["vc_eer_ratio_sd"] = None, None
        if len(ap_ratios) == len(seeds):
            summary["ap_eer_ratio_mean"], summary["ap_eer_ratio_sd"] = _mean_and_sd(ap_ratios)
        else:
            summary["ap_eer_ratio_mean"], summary["ap_eer_ratio_sd"] = None, None

        families_out[family] = {"by_seed": by_seed, "summary": summary}

    return {"note": BAND_LIMIT_NOTE, "families": families_out}


def _pct(value: float, digits: int = 4) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _pp(value: float, digits: int = 4) -> str:
    return f"{100.0 * value:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Báo cáo kết quả đánh giá test-full (36 lượt & bootstrap ghép cặp)",
        "",
        f"- Quyết định áp dụng: {', '.join(report['decision'])}",
        f"- Phạm vi: `{report['scope']}` (`closed_test_full_v1`), **{report['samples']:,}** mẫu / **{report['shards']}** shard.".replace(",", "."),
        f"- Quy mô tổng hợp: **{report['model_count']}** mô hình, **{report['run_count']}** lượt mô hình × điều kiện, **{len(report['paired_comparisons'])}** phép `paired_speaker_bootstrap`.",
        f"- Tham số bootstrap: `n_resamples={report['bootstrap_parameters']['n_resamples']}`, `seed={report['bootstrap_parameters']['seed']}`, `confidence={report['bootstrap_parameters']['confidence']}`.",
        f"- Thời điểm tạo (UTC): `{report['created_utc']}`.",
        "",
        "## 1. Bảng kết quả từng lượt (36 lượt)",
        "",
        "> Ghi chú: Replay (~120 mẫu trên test-full) chỉ mang tính mô tả, không dùng để kết luận (D032 mục 5). Threshold giữ cố định từ dev-full của chính checkpoint trong registry.",
        "",
        "| Model ID | Họ | Seed | Điều kiện | EER test | EER dev | Chênh (test−dev, đ%) | ROC-AUC | Macro-F1 | FPR (dev thr) | FNR (dev thr) | Threshold dev | EER VC | EER AP | EER Replay (mô tả) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in report["runs"]:
        pa = run["per_attack_eer"]
        vc_eer = _pct(pa["voice_conversion"]["eer"]) if "voice_conversion" in pa else "—"
        ap_eer = _pct(pa["adversarial_attack"]["eer"]) if "adversarial_attack" in pa else "—"
        rp_eer = _pct(pa["replay"]["eer"]) if "replay" in pa else "—"
        diff_pp = 100.0 * (run["eer"] - run["dev_eer"])
        lines.append(
            f"| {run['model_id']} | {run['family']} | {run['training_seed']} | {run['condition']} | "
            f"{_pct(run['eer'])} | {_pct(run['dev_eer'])} | {diff_pp:+.4f} | "
            f"{run['roc_auc']:.6f} | {run['macro_f1']:.6f} | {_pct(run['fpr'])} | {_pct(run['fnr'])} | "
            f"{run['decision_threshold']:.6g} | {vc_eer} | {ap_eer} | {rp_eer} |"
        )

    lines.extend(
        [
            "",
            "## 2. Trung bình ± SD mẫu qua 3 seed và đối chiếu dev-full ↔ test-full (12 nhóm)",
            "",
            "| Họ mô hình | Điều kiện | EER test (TB ± SD, %) | EER dev (TB ± SD, %) | ROC-AUC (TB ± SD) | Macro-F1 (TB ± SD) | FPR (TB ± SD, %) | FNR (TB ± SD, %) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for grp in report["group_summaries"]:
        lines.append(
            f"| {grp['family']} | {grp['condition']} | "
            f"{100.0 * grp['eer_mean']:.4f}% ± {100.0 * grp['eer_sd']:.4f} đ% | "
            f"{100.0 * grp['dev_eer_mean']:.4f}% ± {100.0 * grp['dev_eer_sd']:.4f} đ% | "
            f"{grp['roc_auc_mean']:.6f} ± {grp['roc_auc_sd']:.6f} | "
            f"{grp['macro_f1_mean']:.6f} ± {grp['macro_f1_sd']:.6f} | "
            f"{100.0 * grp['fpr_mean']:.4f}% ± {100.0 * grp['fpr_sd']:.4f} đ% | "
            f"{100.0 * grp['fnr_mean']:.4f}% ± {100.0 * grp['fnr_sd']:.4f} đ% |"
        )

    lines.extend(
        [
            "",
            "## 3. Khoảng tin cậy 95% speaker_bootstrap theo từng hệ thống (6 hệ thống × 3 seed)",
            "",
            "> Bootstrap theo cụm người nói (1.000 lần lặp, seed 2026) đo dao động do tập người nói đánh giá, không phải SD qua seed huấn luyện.",
            "",
            "| Hệ thống | Điều kiện | Seed | Model ID | EER (%) | CI 95% EER (%) | ROC-AUC | CI 95% ROC-AUC | Số người nói | Số lần hợp lệ |",
            "|---|---|---:|---|---:|---|---:|---|---:|---:|",
        ]
    )
    for sys_entry in report["system_bootstrap_ci"].values():
        for seed_str, ci in sys_entry["by_seed"].items():
            eer_ci = ci["eer"]
            auc_ci = ci["roc_auc"]
            lines.append(
                f"| {sys_entry['family']} | {sys_entry['condition']} | {seed_str} | {ci['model_id']} | "
                f"{_pct(eer_ci['estimate'])} | [{_pct(eer_ci['ci_low'])}; {_pct(eer_ci['ci_high'])}] | "
                f"{auc_ci['estimate']:.6f} | [{auc_ci['ci_low']:.6f}; {auc_ci['ci_high']:.6f}] | "
                f"{ci['speakers']} | {ci['valid_resamples']}/{ci['requested_resamples']} |"
            )

    lines.extend(
        [
            "",
            "## 4. So sánh ghép cặp theo người nói (18 phép paired_speaker_bootstrap)",
            "",
            "> Hướng hiệu: `EER(a) - EER(b)` (đơn vị: điểm phần trăm; giá trị âm nghĩa là hệ thống `a` có EER thấp hơn `b`).",
            "",
            "| Quyết định | Nhóm so sánh | Seed | EER(a) % | EER(b) % | Hiệu EER(a)−EER(b) (đ%) | CI 95% hiệu (đ%) | Tỉ lệ a < b |",
            "|---|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for cmp_item in report["paired_comparisons"]:
        diff = cmp_item["paired_eer_difference"]
        lines.append(
            f"| {cmp_item['decision']} | `{cmp_item['group']}` | {cmp_item['training_seed']} | "
            f"{_pct(cmp_item['a']['eer'])} | {_pct(cmp_item['b']['eer'])} | "
            f"{_pp(diff['estimate'])} | [{_pp(diff['ci_low'])}; {_pp(diff['ci_high'])}] | {diff['fraction_a_lower']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Tóm tắt hiệu theo nhóm (TB ± SD mẫu qua 3 seed)",
            "",
            "| Quyết định | Nhóm so sánh (a − b) | Hiệu từng seed (đ%) | TB ± SD mẫu của hiệu (đ%) |",
            "|---|---|---|---|",
        ]
    )
    b0_s2_diff: float | None = None
    x1_s2_diff: float | None = None
    for pgrp in report["paired_group_summaries"]:
        seed_vals = ", ".join(f"{s}: {100.0 * v:+.4f}" for s, v in pgrp["differences_by_seed"].items())
        lines.append(
            f"| {pgrp['decision']} | `{pgrp['group']}` | {seed_vals} | "
            f"{100.0 * pgrp['mean_difference']:+.4f} ± {100.0 * pgrp['sd_difference']:.4f} |"
        )
        if pgrp["group"] == "B0-v2_original_minus_B0-v2-scale2_original":
            b0_s2_diff = float(pgrp["mean_difference"])
        elif pgrp["group"] == "X1_original_minus_X1-scale2_original":
            x1_s2_diff = float(pgrp["mean_difference"])

    if b0_s2_diff is not None and x1_s2_diff is not None:
        lines.extend(
            [
                "",
                f"- Mô tả D036 mục 8 (chênh lệch mức thay đổi ×1 → ×2): TB hiệu `EER(×1) − EER(×2)` của B0 v2 là **{100.0 * b0_s2_diff:+.4f} điểm %**, của X1 cuối là **{100.0 * x1_s2_diff:+.4f} điểm %** (chênh giữa hai mức thay đổi: {100.0 * (b0_s2_diff - x1_s2_diff):+.4f} điểm %).",
            ]
        )

    bl = report["band_limit_descriptive"]
    lines.extend(
        [
            "",
            "## 5. Band-limit mô tả trên test-full (D032 mục 6, chỉ B0 v2 và X1)",
            "",
            f"> **{bl['note']}**",
            "",
            "| Họ mô hình | Seed | original | roundtrip_40k | lowpass_7k | lowpass_4k | ΔFPR bonafide (đ%) | Tỉ số EER VC (lp7k/orig) | Tỉ số EER AP (lp7k/orig) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for family in BAND_LIMIT_FAMILIES:
        fam_block = bl["families"][family]
        for seed_str, item in fam_block["by_seed"].items():
            eers = item["eer_by_condition"]
            vc_r = f"{item['vc_eer_ratio_lowpass_7k_over_original']:.4f}" if item["vc_eer_ratio_lowpass_7k_over_original"] is not None else "—"
            ap_r = f"{item['ap_eer_ratio_lowpass_7k_over_original']:.4f}" if item["ap_eer_ratio_lowpass_7k_over_original"] is not None else "—"
            lines.append(
                f"| {family} | {seed_str} | {_pct(eers['original'])} | {_pct(eers['roundtrip_40k'])} | "
                f"{_pct(eers['lowpass_7k'])} | {_pct(eers['lowpass_4k'])} | "
                f"{item['delta_fpr_bonafide_pp']:+.4f} | {vc_r} | {ap_r} |"
            )
        summ = fam_block["summary"]
        vc_s = f"{summ['vc_eer_ratio_mean']:.4f} ± {summ['vc_eer_ratio_sd']:.4f}" if summ["vc_eer_ratio_mean"] is not None else "—"
        ap_s = f"{summ['ap_eer_ratio_mean']:.4f} ± {summ['ap_eer_ratio_sd']:.4f}" if summ["ap_eer_ratio_mean"] is not None else "—"
        lines.append(
            f"| **{family} (TB ± SD)** | 3 seed | — | — | — | — | "
            f"{summ['delta_fpr_bonafide_pp_mean']:+.4f} ± {summ['delta_fpr_bonafide_pp_sd']:.4f} | {vc_s} | {ap_s} |"
        )

    lines.extend(
        [
            "",
            "## 6. Ma trận nhầm lẫn tại threshold dev (36 lượt)",
            "",
            "| Model ID | Điều kiện | TN (bonafide đúng) | FP (bonafide nhầm spoof) | FN (spoof nhầm bonafide) | TP (spoof đúng) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for run in report["runs"]:
        c = run["confusion"]
        lines.append(f"| {run['model_id']} | {run['condition']} | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} |")

    lines.extend(
        [
            "",
            "## 7. Giới hạn diễn giải và tuân thủ giao thức",
            "",
            "- **Không hiệu chỉnh đa so sánh (D032):** 18 phép `paired_speaker_bootstrap` (1.000 lần lặp, CI 95%) trải trên nhiều cặp và 3 seed huấn luyện đều không hiệu chỉnh đa so sánh; mọi chênh lệch nhỏ cần diễn giải thận trọng.",
            "- **Replay chỉ mô tả (D032 mục 5):** Nhóm `replay` trên test-full chỉ có khoảng 120 mẫu, không dùng để rút kết luận tổng quát.",
            "- **Band-limit trên test-full chỉ mô tả (D031, D032 mục 6):** Bốn điều kiện band-limit và các chỉ báo (`ΔFPR bonafide`, tỉ số EER VC/AP) trên test-full chỉ để báo cáo và đối chiếu với dev-full; không suy nhân quả tuyệt đối và không dùng để đổi mô hình, threshold, seed hay giao thức.",
            "- **Giới hạn phạm vi:** Kết quả chỉ áp dụng cho `VSASV-HF-public-snapshot-v1` (mô hình ×1 train trên 15.885 mẫu, ×2 trên 31.770 mẫu) trong giao thức `closed_train/dev/test` speaker-disjoint; **không** tuyên bố tái lập official VSASV hoặc unseen TTS engines.",
        ]
    )
    return "\n".join(lines) + "\n"


def summarize_test_results(
    scoring_root: Path = DEFAULT_ROOT,
    *,
    permits_dir: Path = DEFAULT_PERMITS_DIR,
    registry_paths: Sequence[Path] = DEFAULT_REGISTRIES,
    config_path: Path = DEFAULT_CONFIG,
    expected_samples: int | None = None,
    expected_shards: int | None = None,
    expected_runs: int | None = EXPECTED_RUNS,
) -> dict[str, Any]:
    """Đọc, kiểm hợp lệ và tổng hợp kết quả test-full cùng bootstrap ghép cặp."""
    started = time.perf_counter()
    target_samples = EXPECTED_SAMPLES if expected_samples is None else expected_samples
    target_shards = EXPECTED_SHARDS if expected_shards is None else expected_shards
    bootstrap_params = _validate_bootstrap_config(config_path)
    registry_by_id, registry_meta = _load_registries(registry_paths)
    runs, permit_meta, _, labels, speakers = _load_and_validate_runs(
        scoring_root,
        permits_dir,
        registry_by_id,
        expected_samples=target_samples,
        expected_runs=expected_runs,
    )

    by_key = {(r["family"], r["training_seed"], r["condition"]): r for r in runs}
    group_summaries = _compute_group_summaries(runs)
    system_bootstrap_ci = _compute_system_bootstrap(by_key, labels, speakers, bootstrap_params)
    paired_comparisons, paired_group_summaries = _compute_paired_comparisons(by_key, labels, speakers, bootstrap_params)
    band_limit_descriptive = _compute_band_limit_descriptive(by_key)

    inputs = [
        {
            "model_id": r["model_id"],
            "condition": r["condition"],
            "permit_file": r["permit_file"],
            "path": r["input_path"],
            "sha256": r["input_sha256"],
        }
        for r in runs
    ]
    public_runs = [{k: v for k, v in r.items() if k != "_scores"} for r in runs]

    return {
        "schema_version": 1,
        "decision": ["D032", "D035", "D036"],
        "scope": "test-full",
        "samples": target_samples,
        "shards": target_shards,
        "speakers": len(set(speakers)),
        "model_count": len({r["model_id"] for r in runs}),
        "run_count": len(runs),
        "bootstrap_parameters": bootstrap_params,
        "permits": permit_meta,
        "registries": registry_meta,
        "inputs": inputs,
        "runs": public_runs,
        "group_summaries": group_summaries,
        "system_bootstrap_ci": system_bootstrap_ci,
        "paired_comparisons": paired_comparisons,
        "paired_group_summaries": paired_group_summaries,
        "band_limit_descriptive": band_limit_descriptive,
        "created_utc": utc(),
        "seconds": time.perf_counter() - started,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--permits-dir", type=Path, default=DEFAULT_PERMITS_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registries", nargs="+", type=Path, default=list(DEFAULT_REGISTRIES))
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        report = summarize_test_results(
            args.root,
            permits_dir=args.permits_dir,
            registry_paths=args.registries,
            config_path=args.config,
        )
        atomic_json(args.output_json, report)
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(report), encoding="utf-8", newline="\n")
        print(f"Đã tổng hợp test-full: {report['run_count']} lượt, {len(report['paired_comparisons'])} phép ghép cặp.")
        return 0
    except Exception as exc:
        print("LỖI tổng hợp test-full: " + str(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
