"""Sinh bảng Phụ lục 1–3 dạng Markdown từ báo cáo JSON và docs/decisions.md."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


CONDITION_LABELS: dict[str, str] = {
    "original": "Gốc",
    "roundtrip_40k": "Chu trình 16→40→16 kHz",
    "lowpass_7k": "Lọc 7 kHz",
    "lowpass_4k": "Lọc 4 kHz",
}

REGISTRY_SPECS: tuple[tuple[str, str], ...] = (
    ("model_registry_v1", "Chính"),
    ("model_registry_x1r", "X1R"),
    ("model_registry_scale2", "×2"),
)

DECISION_HEADING_RE = re.compile(r"^## (\d{4})-(\d{2})-(\d{2}) — (D\d{3}): (.*)$")


def format_percent(value: float, decimals: int = 2) -> str:
    """Định dạng tỷ lệ dạng phần trăm dùng dấu phẩy thập phân."""
    return f"{value * 100:.{decimals}f}".replace(".", ",") + "%"


def format_decimal(value: float, decimals: int = 4) -> str:
    """Định dạng số thập phân dùng dấu phẩy."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp JSON nguồn: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Tệp JSON không hợp lệ ({path}): {exc}") from exc


def build_pl1_lines(test_results_path: Path) -> list[str]:
    """Sinh bảng Phụ lục 1 (36 lượt chấm test-full)."""
    data = _load_json(test_results_path)
    runs = data.get("runs")
    if not isinstance(runs, list):
        raise ValueError(f"Thiếu danh sách 'runs' trong {test_results_path}")

    lines: list[str] = [
        "| Mã mô hình | Điều kiện | EER test | EER dev | ROC-AUC | Macro-F1 | FPR | FNR | EER VC | EER AP | EER replay (mô tả) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        condition = run["condition"]
        if condition not in CONDITION_LABELS:
            raise ValueError(f"Điều kiện đánh giá không hợp lệ: {condition!r}")
        pa = run["per_attack_eer"]
        lines.append(
            f"| {run['model_id']} | {CONDITION_LABELS[condition]} | "
            f"{format_percent(run['eer'])} | {format_percent(run['dev_eer'])} | "
            f"{format_decimal(run['roc_auc'])} | {format_decimal(run['macro_f1'])} | "
            f"{format_percent(run['fpr'])} | {format_percent(run['fnr'])} | "
            f"{format_percent(pa['voice_conversion']['eer'])} | "
            f"{format_percent(pa['adversarial_attack']['eer'])} | "
            f"{format_percent(pa['replay']['eer'])} |"
        )
    lines.append(f"<!-- sinh từ reports/test_results_v1.json ({len(runs)} lượt) -->")
    return lines


def build_pl2_lines(reports_dir: Path) -> list[str]:
    """Sinh bảng Phụ lục 2 (18 mục trong ba sổ đăng ký mô hình) và kiểm SHA-256."""
    lines: list[str] = [
        "| Mã mô hình | Sổ | Hạt giống | Epoch tốt nhất | Mẫu huấn luyện | EER dev-full | Ngưỡng dev | SHA-256 trạng thái lưu (16 ký tự đầu) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for reg_name, label in REGISTRY_SPECS:
        reg_path = reports_dir / f"{reg_name}.json"
        reg_data = _load_json(reg_path)
        entries = reg_data.get("entries")
        if not isinstance(entries, list):
            raise ValueError(f"Thiếu danh sách 'entries' trong {reg_path}")
        for entry in entries:
            ckpt_sha = entry.get("checkpoint_sha256")
            reported_sha = entry.get("reported_checkpoint_sha256")
            if ckpt_sha != reported_sha:
                raise ValueError(
                    f"Mã băm SHA-256 không khớp cho mô hình {entry.get('model_id')!r} "
                    f"trong {reg_path}: checkpoint_sha256={ckpt_sha!r}, "
                    f"reported_checkpoint_sha256={reported_sha!r}"
                )
            train_samples = entry.get("train_samples") or (31770 if label == "×2" else 15885)
            prefix = (
                f"| {entry['model_id']} | {label} | {entry['training_seed']} | "
                f"{entry['best_epoch']} | {train_samples:,}"
            ).replace(",", ".")
            threshold_str = format(entry["decision_threshold"], ".6g").replace(".", ",")
            lines.append(
                f"{prefix} | {format_percent(entry['dev_eer'], 4)} | "
                f"{threshold_str} | `{ckpt_sha[:16]}` |"
            )
    lines.append(
        "<!-- sinh từ reports/model_registry_v1.json, model_registry_x1r.json, "
        "model_registry_scale2.json; SHA lấy bằng script -->"
    )
    return lines


def build_pl3_lines(decisions_path: Path) -> list[str]:
    """Sinh bảng Phụ lục 3 (danh sách quyết định từ docs/decisions.md)."""
    if not decisions_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp quyết định: {decisions_path}")

    lines: list[str] = [
        "| Mã | Ngày | Nội dung |",
        "|---|---|---|",
    ]
    for raw_line in decisions_path.read_text(encoding="utf-8").splitlines():
        match = DECISION_HEADING_RE.match(raw_line.strip())
        if match:
            lines.append(
                f"| {match.group(4)} | {match.group(3)}/{match.group(2)}/{match.group(1)} | {match.group(5)} |"
            )
    lines.append("<!-- sinh từ tiêu đề docs/decisions.md -->")
    return lines


def generate_appendix_tables(repo_root: Path) -> dict[str, list[str]]:
    """Sinh cả ba bảng Phụ lục 1–3 dạng danh sách dòng Markdown."""
    reports_dir = repo_root / "reports"
    return {
        "PL_A": build_pl1_lines(reports_dir / "test_results_v1.json"),
        "PL_B": build_pl2_lines(reports_dir),
        "PL_C": build_pl3_lines(repo_root / "docs" / "decisions.md"),
    }


def render_appendix_markdown(repo_root: Path) -> str:
    """Gộp ba bảng Phụ lục 1–3 thành chuỗi Markdown hoàn chỉnh."""
    sections = generate_appendix_tables(repo_root)
    out: list[str] = []
    for key in ("PL_A", "PL_B", "PL_C"):
        out.append(f"### {key}")
        out.extend(sections[key])
    return "\n".join(out) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sinh bảng Phụ lục 1–3 dạng Markdown từ báo cáo JSON và docs/decisions.md."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Thư mục gốc kho mã nguồn (mặc định: thư mục hiện tại).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Đường dẫn tệp Markdown đầu ra (mặc định: in ra stdout).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    content = render_appendix_markdown(args.repo_root)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content, encoding="utf-8")
    else:
        sys.stdout.write(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
