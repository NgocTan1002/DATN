"""Kiểm thử cho scripts/build_report_appendix.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_report_appendix import (
    build_pl2_lines,
    generate_appendix_tables,
    main as appendix_main,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
APPENDIX_MD = REPO_ROOT / "baocao" / "bao_cao_cuoi" / "95_phu_luc.md"


def _extract_table_block(md_text: str, caption_prefix: str, end_comment_prefix: str) -> list[str]:
    """Trích khối bảng Markdown từ dòng tiêu đề bảng đến hết dòng chú thích nguồn."""
    lines = md_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith(caption_prefix):
            start_idx = idx
            break
    if start_idx is None:
        raise AssertionError(f"Không tìm thấy chú thích bảng: {caption_prefix}")

    table_start: int | None = None
    for idx in range(start_idx + 1, len(lines)):
        if lines[idx].startswith("|"):
            table_start = idx
            break
    if table_start is None:
        raise AssertionError(f"Không tìm thấy đầu bảng sau {caption_prefix}")

    for idx in range(table_start, len(lines)):
        if lines[idx].startswith(end_comment_prefix):
            return lines[table_start : idx + 1]
    raise AssertionError(f"Không tìm thấy dòng chú thích kết bảng: {end_comment_prefix}")


class TestBuildReportAppendix(unittest.TestCase):
    def test_generated_tables_match_95_phu_luc_exactly(self) -> None:
        md_text = APPENDIX_MD.read_text(encoding="utf-8")
        generated = generate_appendix_tables(REPO_ROOT)

        expected_pl1 = _extract_table_block(
            md_text,
            "Bảng PL1.1 ",
            "<!-- sinh từ reports/test_results_v1.json",
        )
        expected_pl2 = _extract_table_block(
            md_text,
            "Bảng PL2.1 ",
            "<!-- sinh từ reports/model_registry_v1.json",
        )
        expected_pl3 = _extract_table_block(
            md_text,
            "Bảng PL3.1 ",
            "<!-- sinh từ tiêu đề docs/decisions.md",
        )

        self.assertEqual(generated["PL_A"], expected_pl1)
        self.assertEqual(generated["PL_B"], expected_pl2)
        self.assertEqual(generated["PL_C"], expected_pl3)

    def test_sha_mismatch_raises_vietnamese_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reports_dir = Path(tmpdir)
            for reg_name in ("model_registry_v1", "model_registry_x1r", "model_registry_scale2"):
                entry = {
                    "model_id": f"dummy-{reg_name}",
                    "training_seed": 2026,
                    "best_epoch": 1,
                    "train_samples": 15885,
                    "dev_eer": 0.05,
                    "decision_threshold": 0.5,
                    "checkpoint_sha256": "a" * 64,
                    "reported_checkpoint_sha256": (
                        "b" * 64 if reg_name == "model_registry_x1r" else "a" * 64
                    ),
                }
                (reports_dir / f"{reg_name}.json").write_text(
                    json.dumps({"entries": [entry]}),
                    encoding="utf-8",
                )

            with self.assertRaises(ValueError) as ctx:
                build_pl2_lines(reports_dir)
            self.assertIn("SHA-256 không khớp", str(ctx.exception))

    def test_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "pl_out.md"
            rc = appendix_main(["--repo-root", str(REPO_ROOT), "--out", str(out_path)])
            self.assertEqual(rc, 0)
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("### PL_A", content)
            self.assertIn("### PL_B", content)
            self.assertIn("### PL_C", content)


if __name__ == "__main__":
    unittest.main()
