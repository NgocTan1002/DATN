"""T23: snapshot registry nháp từ best dev-full, không đọc dữ liệu test."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import uuid

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/test_evaluation.json"
DRAFT = ROOT / "reports/model_registry_v1_draft.json"
# src/training/full_training.py::run_training chỉ gán hai stop_reason này;
# khi chưa kết thúc, hàm trả status="paused". scripts/train_b0_full.py ghi
# result["status"] vào report B0 v2. Report/controller XLS-R D028 đã lưu của
# X0 seed2026 và X1-L8-lr3e-5 seed2026 lần lượt xác nhận max_epochs/early_stopped.
TERMINAL_SOURCE_STATUSES: frozenset[str] = frozenset({"early_stopped", "max_epochs"})
LOWPASS_7K_COEFFICIENT_SHA256 = "973b82a36db8dab4f802de2102c5feed2bfb8cf6bb5846472c07d9984ab4c977"
X1R_RUN_ID = "X1-L8-lr3e-5-lp7k"
X1R_SEEDS = (2026, 2027, 2028)
BASE_PIPELINE = {
    "amplitude_policy": "peak",
    "sample_rate": 16000,
    "segment_samples": 64000,
    "evaluation_crop": "center",
    "xlsr_normalization": "processor_zero_mean_unit_variance",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(canonical(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def reject_test_path(path: Path) -> None:
    require("closed_test" not in str(path).lower(), "T23 từ chối đọc đường dẫn dữ liệu test.")


def model_id(entry: dict[str, Any]) -> str:
    if str(entry.get("family", "")).endswith("-scale2"):
        return f"scale2-{entry['run_id']}-seed{entry['training_seed']}"
    return f"{entry['run_id']}-seed{entry['training_seed']}"


def protocol_sha256(config: dict[str, Any]) -> str:
    # Gate, digest registry và xác nhận vận hành không tham gia digest này:
    # tránh vòng lặp registry_sha256 <-> checksum của config khi mở gate sau này.
    decision = config.get("decision")
    if decision == "D035":
        keys: tuple[str, ...] = (
            "decision",
            "required_models",
            "claude_verified",
            "bootstrap",
            "conditions_by_family",
            "input_condition",
            "pipeline",
            "dev",
            "test",
        )
    elif decision == "D036":
        keys = (
            "decision",
            "required_models",
            "claude_verified",
            "bootstrap",
            "conditions_by_family",
            "pipeline",
            "dev",
            "test",
            "train",
        )
    else:
        keys = ("decision", "required_models", "claude_verified", "bootstrap", "conditions_by_family", "pipeline", "dev", "test")
    return hashlib.sha256(canonical({key: config[key] for key in keys})).hexdigest()


def _validate_x1r_filter(filter_spec: Any) -> None:
    require(isinstance(filter_spec, dict), "Khối filter X1R không hợp lệ.")
    expected_fields = {
        "operation": "linear_phase_windowed_sinc",
        "cutoff_hz": 7000,
        "taps": 513,
        "window": "symmetric_Hann",
        "sample_rate": 16000,
        "fft_length": 65536,
        "delay_compensation_samples": 256,
        "boundary": "zero_extension",
        "coefficient_float32_sha256": LOWPASS_7K_COEFFICIENT_SHA256,
        "repeak": True,
    }
    for key, value in expected_fields.items():
        require(filter_spec.get(key) == value, f"Tham số bộ lọc X1R không khớp D035 ở mục {key}.")


def validate_config(config: dict[str, Any]) -> None:
    decision = config.get("decision")
    if decision == "D032":
        expected = {(family, seed) for family in ("B0-v2", "X0", "X1") for seed in (2026, 2027, 2028)}
        specs = config["required_models"]
        require(len(specs) == 9 and {(x["family"], x["training_seed"]) for x in specs} == expected,
                "Config phải có đúng9 mục mô hình-seed D032.")
        for item in specs:
            require(item["run_id"] == {"B0-v2": "B0-v2", "X0": "X0", "X1": "X1-L8-lr3e-5"}[item["family"]],
                    "Run không đúng cấu hình D032.")
            reject_test_path(Path(item["source_report"]))
        require(set(config["claude_verified"]).issubset({model_id(x) for x in specs}), "Danh sách Claude kiểm có mục ngoài registry.")
        require(config["bootstrap"] == {"n_resamples": 1000, "seed": 2026, "confidence": .95}, "Bootstrap khác D032.")
        conditions = ["original", "roundtrip_40k", "lowpass_7k", "lowpass_4k"]
        require(config["conditions_by_family"] == {"B0-v2": conditions, "X0": ["original"], "X1": conditions},
                "Điều kiện band-limit khác D032.")
        require(config["pipeline"] == BASE_PIPELINE, "Pipeline khác D032.")
        return

    if decision == "D036":
        expected = {(family, seed) for family in ("B0-v2-scale2", "X1-scale2") for seed in (2026, 2027, 2028)}
        specs = config["required_models"]
        require(
            len(specs) == 6 and {(x["family"], x["training_seed"]) for x in specs} == expected,
            "Config phải có đúng 6 mục mô hình-seed D036.",
        )
        run_ids = {"B0-v2-scale2": "B0-v2", "X1-scale2": "X1-L8-lr3e-5"}
        for item in specs:
            require(item["run_id"] == run_ids[item["family"]], "Run không đúng cấu hình D036.")
            reject_test_path(Path(item["source_report"]))
        require(set(config["claude_verified"]).issubset({model_id(x) for x in specs}), "Danh sách Claude kiểm có mục ngoài registry.")
        require(config["bootstrap"] == {"n_resamples": 1000, "seed": 2026, "confidence": .95}, "Bootstrap khác D036.")
        require(
            config["conditions_by_family"] == {"B0-v2-scale2": ["original"], "X1-scale2": ["original"]},
            "Điều kiện band-limit khác D036.",
        )
        require(config["pipeline"] == BASE_PIPELINE, "Pipeline khác D036.")
        train_cfg = config.get("train")
        require(isinstance(train_cfg, dict) and train_cfg.get("samples") == 31770, "Cấu hình train scale2 phải có train.samples == 31770.")
        return

    require(decision == "D035", "Config phải tham chiếu D032, D035 hoặc D036 chính thức.")
    expected = {("X1R", seed) for seed in X1R_SEEDS}
    specs = config["required_models"]
    require(len(specs) == 3 and {(x["family"], x["training_seed"]) for x in specs} == expected,
            "Config phải có đúng 3 mục mô hình-seed X1R D035.")
    for item in specs:
        require(item["run_id"] == X1R_RUN_ID, "Run không đúng cấu hình X1R D035.")
        reject_test_path(Path(item["source_report"]))
        note = item.get("verification_note")
        require(isinstance(note, str) and bool(note.strip()), "Mục X1R thiếu verification_note.")
        if item["training_seed"] == 2026:
            require("T30B 9 epoch + T32B resume" in note, "Mục X1R seed 2026 phải ghi chú T30B 9 epoch + T32B resume.")
    require(set(config["claude_verified"]).issubset({model_id(x) for x in specs}), "Danh sách Claude kiểm có mục ngoài registry.")
    require(config["bootstrap"] == {"n_resamples": 1000, "seed": 2026, "confidence": .95}, "Bootstrap khác D035.")
    require(config["conditions_by_family"] == {"X1R": ["lowpass_7k"]}, "Điều kiện đầu vào X1R khác D035.")
    input_condition = config.get("input_condition")
    require(
        isinstance(input_condition, dict)
        and input_condition.get("decision") == "D035"
        and input_condition.get("condition") == "lowpass_7k"
        and input_condition.get("base_run_id") == "X1-L8-lr3e-5",
        "Khối input_condition khác D035.",
    )
    _validate_x1r_filter(input_condition.get("filter"))
    require(config["pipeline"] == {**BASE_PIPELINE, "input_condition": "lowpass_7k"}, "Pipeline X1R khác D035.")


def _checkpoint_path(root: Path, report_path: Path, spec: dict[str, Any], generation: str) -> Path:
    """Xác định đường dẫn checkpoint best theo family và decision."""
    family = spec["family"]
    seed = spec["training_seed"]
    if family == "B0-v2":
        return root / "checkpoints" / f"b0_v2_seed{seed}" / generation / "checkpoint.pt"
    if family == "B0-v2-scale2":
        return root / "checkpoints" / f"b0_v2_scale2_seed{seed}" / generation / "checkpoint.pt"
    if family == "X1-scale2":
        return report_path.parent.parent / "checkpoints" / f"xlsr_scale2_{spec['run_id']}_seed{seed}" / generation / "checkpoint.pt"
    return report_path.parent.parent / "checkpoints" / f"xlsr_{spec['run_id']}_seed{seed}" / generation / "checkpoint.pt"


def build_registry(config: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    validate_config(config)
    decision = config["decision"]
    entries = []
    for spec in config["required_models"]:
        entry = {**spec, "model_id": model_id(spec), "claude_verified": model_id(spec) in config["claude_verified"],
                 "status": "missing", "missing_reason": "source_report"}
        if decision == "D035":
            entry["input_condition"] = config["input_condition"]["condition"]
        report_path = root / spec["source_report"]
        reject_test_path(report_path)
        if not report_path.is_file():
            entries.append(entry)
            continue
        report = load_json(report_path)
        source_status = report.get("status")
        terminal = isinstance(source_status, str) and source_status in TERMINAL_SOURCE_STATUSES
        entry.update(source_status=source_status, source_report_sha256=sha256_file(report_path))
        if not terminal:
            entry.update(status="incomplete", missing_reason="source_not_terminal")
        best = report["controller"].get("best")
        point = report["checkpoints"].get("best")
        if best is None or point is None:
            require(not terminal, "Report đã kết thúc nhưng thiếu best checkpoint: " + entry["model_id"])
            entries.append(entry)
            continue
        generation = best["generation"]
        require(re.fullmatch(r"g-[0-9a-f]{32}", generation) is not None and generation == point["generation"],
                "Generation best trong report/checkpoint pointer lệch: " + entry["model_id"])
        identity = report.get("identity")
        require((identity or report)["training_seed"] == spec["training_seed"], "Seed report lệch registry.")
        if identity:
            require(identity["run_id"] == spec["run_id"] and identity["data_seed"] == 2026, "Identity run/data_seed lệch.")
        if decision == "D035":
            report_ic = (identity or {}).get("input_condition")
            require(
                isinstance(report_ic, dict)
                and report_ic.get("decision") == "D035"
                and report_ic.get("condition") == config["input_condition"]["condition"]
                and report_ic.get("base_run_id") == config["input_condition"]["base_run_id"]
                and report_ic.get("filter") == config["input_condition"]["filter"],
                "Identity input_condition không khớp D035: " + entry["model_id"],
            )
        if decision == "D036":
            require(report.get("train_samples") == 31770, "Report scale2 phải có train_samples == 31770: " + entry["model_id"])
            require(
                report.get("development_samples") == 38777,
                "Report scale2 phải có development_samples == 38777: " + entry["model_id"],
            )
            if spec["family"] == "B0-v2-scale2":
                require(report.get("decision") == "D036", "Report B0 scale2 phải có decision == D036: " + entry["model_id"])
        checkpoint = _checkpoint_path(root, report_path, spec, generation)
        reject_test_path(checkpoint)
        dev = best["development"]
        require(math.isfinite(dev["decision_threshold"]) and 0 <= dev["eer"] <= 1, "Metric/threshold best không hợp lệ.")
        entry.update(checkpoint=str(checkpoint.relative_to(root)), generation=generation, best_epoch=best["epoch"],
            decision_threshold=dev["decision_threshold"], dev_eer=dev["eer"],
            source_tree_sha256=(identity or report).get("source_tree_sha256"), identity=identity,
            development_samples=report["development_samples"], reported_checkpoint_sha256=point["checkpoint_sha256"],
            missing_reason="checkpoint" if terminal else "source_not_terminal")
        if decision == "D036":
            entry["train_samples"] = report["train_samples"]
        if checkpoint.is_file():
            actual = sha256_file(checkpoint)
            require(actual == point["checkpoint_sha256"], "SHA-256 checkpoint lệch report: " + entry["model_id"])
            entry["checkpoint_sha256"] = actual
            if terminal:
                entry.update(status="present", missing_reason=None)
        entries.append(entry)
    result = {"schema_version": 1, "decision": decision, "role": "draft", "snapshot_utc": utc(),
              "protocol_sha256": protocol_sha256(config), "entries": entries,
              "complete": all(x["status"] == "present" and x["claude_verified"] for x in entries),
              "use_test": False, "test_gate_open": config["test_gate_open"],
              "scope": "Checkpoint chọn trên dev-full, chưa chấm test."}
    if decision == "D035":
        result["input_condition"] = config["input_condition"]
    return result


def validate_registry(registry: dict[str, Any], config: dict[str, Any], *, complete: bool = False) -> None:
    validate_config(config)
    decision = config["decision"]
    expected_count = {"D032": 9, "D035": 3, "D036": 6}[decision]
    require(registry["decision"] == decision and registry["protocol_sha256"] == protocol_sha256(config),
            f"Registry không khớp config {decision}.")
    specs = {model_id(x): x for x in config["required_models"]}
    entries = registry["entries"]
    require(len(entries) == expected_count and {x["model_id"] for x in entries} == set(specs), "Registry thiếu/thừa/trùng mục.")
    if decision == "D035":
        require(registry.get("input_condition") == config["input_condition"], "Registry X1R lệch input_condition.")
    for entry in entries:
        spec = specs[entry["model_id"]]
        require(all(entry[key] == spec[key] for key in ("family", "run_id", "training_seed", "source_report")),
                "Mục registry lệch cấu hình.")
        if decision == "D035":
            require(entry.get("input_condition") == "lowpass_7k", "Mục X1R thiếu hoặc sai input_condition.")
            require(entry.get("verification_note") == spec["verification_note"], "Mục X1R lệch verification_note.")
        require(entry["claude_verified"] == (entry["model_id"] in config["claude_verified"]), "Trạng thái Claude kiểm lệch config.")
    if complete:
        require(registry["complete"] is True and all(x["status"] == "present" and x["claude_verified"] for x in entries),
                f"Registry chính thức chưa đủ{expected_count} mục present/Claude kiểm.")


def write_markdown(path: Path, registry: dict[str, Any]) -> None:
    if registry["decision"] == "D035":
        filter_sha = registry["input_condition"]["filter"]["coefficient_float32_sha256"]
        lines = [
            "# Registry phụ mô hình X1R — snapshot chưa đầy đủ",
            "",
            f"Quyết định: D035; complete: {registry['complete']}; input_condition: {registry['input_condition']['condition']}",
            f"SHA-256 hệ số bộ lọc 7 kHz: `{filter_sha}`",
            "Snapshot UTC: " + registry["snapshot_utc"],
            "Không phải registry chính thức; không mở cổng test.",
            "",
            "| Mục | Trạng thái | Claude kiểm | Generation | Epoch best | Threshold dev | EER dev % | Ghi chú kiểm |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
        for item in registry["entries"]:
            eer = f"{100*item['dev_eer']:.6f}" if "dev_eer" in item else "—"
            lines.append(
                f"| {item['model_id']} | {item['status']} | {item['claude_verified']} | "
                f"{item.get('generation','—')} | {item.get('best_epoch','—')} | "
                f"{item.get('decision_threshold','—')} | {eer} | {item.get('verification_note','—')} |"
            )
    elif registry["decision"] == "D036":
        lines = [
            "# Registry phụ scale2 (D036) — snapshot chưa đầy đủ",
            "",
            f"Quyết định: D036; complete: {registry['complete']}",
            "Snapshot UTC: " + registry["snapshot_utc"],
            "Không phải registry chính thức; không mở cổng test.",
            "",
            "| Mục | Trạng thái | Claude kiểm | Generation | Epoch best | Threshold dev | EER dev % |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for item in registry["entries"]:
            eer = f"{100*item['dev_eer']:.6f}" if "dev_eer" in item else "—"
            lines.append(
                f"| {item['model_id']} | {item['status']} | {item['claude_verified']} | "
                f"{item.get('generation','—')} | {item.get('best_epoch','—')} | "
                f"{item.get('decision_threshold','—')} | {eer} |"
            )
    else:
        lines = ["# Registry mô hình v1 — snapshot chưa đầy đủ", "", "Quyết định: D032; complete: " + str(registry["complete"]),
                 "Snapshot UTC: " + registry["snapshot_utc"], "Không phải registry chính thức; không mở cổng test.", "",
                 "| Mục | Trạng thái | Claude kiểm | Generation | Threshold dev | EER dev % |", "|---|---|---|---|---:|---:|"]
        for item in registry["entries"]:
            eer = f"{100*item['dev_eer']:.6f}" if "dev_eer" in item else "—"
            lines.append(f"| {item['model_id']} | {item['status']} | {item['claude_verified']} | {item.get('generation','—')} | {item.get('decision_threshold','—')} | {eer} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


FREEZE_COMPARED_KEYS: tuple[str, ...] = (
    "model_id", "checkpoint_sha256", "generation", "decision_threshold", "dev_eer", "source_report_sha256", "identity",
)


def freeze_registry(config: dict[str, Any], draft: dict[str, Any], draft_path: Path, root: Path = ROOT) -> dict[str, Any]:
    """Đóng băng bản nháp thành registry chính thức sau khi dựng lại từ nguồn và đối chiếu từng mục (D037 mục 6)."""
    validate_config(config)
    require(draft.get("role") == "draft", "Chỉ đóng băng từ bản nháp có role=draft.")
    validate_registry(draft, config, complete=True)
    rebuilt = build_registry(config, root)
    require(rebuilt["protocol_sha256"] == draft["protocol_sha256"] == protocol_sha256(config),
            "protocol_sha256 của bản nháp lệch protocol hiện tại.")
    require(len(rebuilt["entries"]) == len(draft["entries"]), "Số mục dựng lại khác bản nháp.")
    draft_by_id = {x["model_id"]: x for x in draft["entries"]}
    for entry in rebuilt["entries"]:
        old = draft_by_id.get(entry["model_id"])
        require(old is not None, "Bản nháp thiếu mục: " + entry["model_id"])
        for key in FREEZE_COMPARED_KEYS:
            require(key in old and key in entry and old[key] == entry[key],
                    f"Bản nháp lệch nguồn ở mục {entry['model_id']}, trường {key}; dừng, không ghi registry.")
        require(old == entry, f"Bản nháp lệch nguồn ở mục {entry['model_id']} (trường khác); dừng, không ghi registry.")
        require(entry["status"] == "present" and entry["claude_verified"] is True, "Mục chưa present/Claude kiểm: " + entry["model_id"])
    require(rebuilt["complete"] is True and draft["complete"] is True, "Registry chưa complete; không đóng băng.")
    frozen = {**draft, "role": "official", "frozen_utc": utc(), "draft_path": str(draft_path.as_posix()),
              "draft_sha256": sha256_file(draft_path),
              "scope": "Registry chính thức đóng băng từ bản nháp đã kiểm; chọn trên dev-full, chưa chấm test."}
    validate_registry(frozen, config, complete=True)
    return frozen


def write_official_markdown(path: Path, registry: dict[str, Any]) -> None:
    """Ghi .md registry chính thức, header khác bản nháp."""
    write_markdown(path, registry)
    lines = path.read_text(encoding="utf-8").splitlines()
    name = {"D035": "X1R (D035)", "D036": "Registry phụ scale2 (D036)"}.get(registry["decision"], "v1 (D032)")
    head = [f"# Registry chính thức — {name}", "",
            f"Đóng băng theo D037 mục 6 lúc {registry['frozen_utc']}; số mục present và Claude kiểm: {len(registry['entries'])}/{len(registry['entries'])}; complete: {registry['complete']}.",
            f"Bản nháp nguồn: `{registry['draft_path']}` (SHA-256 `{registry['draft_sha256']}`).",
            "Cổng test vẫn đóng; registry này chưa chấm test.", ""]
    body = [x for x in lines[1:] if not x.startswith(("Quyết định:", "Snapshot UTC", "Không phải registry chính thức", "# "))]
    while body and body[0] == "":
        body.pop(0)
    path.write_text("\n".join(head + body) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--freeze", action="store_true", help="Đóng băng bản nháp thành registry chính thức.")
    parser.add_argument("--draft", type=Path)
    args = parser.parse_args()
    try:
        if args.freeze:
            require(args.draft is not None, "Chế độ --freeze cần --draft.")
            output_path = args.output if args.output is not None else DRAFT
            config = load_json(args.config)
            frozen = freeze_registry(config, load_json(args.draft), args.draft, root=ROOT)
            require(output_path.resolve() == (ROOT / config["registry_path"]).resolve(),
                    "Registry chính thức phải ghi đúng registry_path của config.")
            require(not output_path.exists(), "Registry chính thức đã tồn tại; không ghi đè.")
            atomic_json(output_path, frozen)
            write_official_markdown(output_path.with_suffix(".md"), frozen)
            print(json.dumps({"status": "official", "entries": len(frozen["entries"]), "sha256": sha256_file(output_path)}, ensure_ascii=False))
            return 0
        forbidden = {
            (ROOT / "reports/model_registry_v1.json").resolve(),
            (ROOT / "reports/model_registry_x1r.json").resolve(),
            (ROOT / "reports/model_registry_scale2.json").resolve(),
        }
        if args.output is not None:
            require(args.output.resolve() not in forbidden, "T23 không tạo registry chính thức.")
        config = load_json(args.config)
        default_name = "reports/model_registry_scale2_draft.json" if config.get("decision") == "D036" else "reports/model_registry_v1_draft.json"
        output_path = args.output if args.output is not None else (ROOT / default_name)
        require(output_path.resolve() not in forbidden, "T23 không tạo registry chính thức.")
        registry = build_registry(config, root=ROOT)
        atomic_json(output_path, registry)
        write_markdown(output_path.with_suffix(".md"), registry)
        print(json.dumps({"status": "draft", "complete": registry["complete"], "entries": len(registry["entries"])}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("LỖI registry: " + str(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
