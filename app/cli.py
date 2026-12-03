"""Giao diện dòng lệnh (CLI) cho chương trình minh họa phát hiện tiếng nói giả mạo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from app.inference import (
    load_demo_audio_config,
    load_demo_model,
    predict_file,
)


def _ensure_utf8_stdio() -> None:
    """Đảm bảo stdout và stderr dùng mã hóa UTF-8 nếu hỗ trợ."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            encoding = (getattr(stream, "encoding", None) or "").lower().replace("_", "-")
            if encoding != "utf-8":
                reconfigure(encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Phát hiện tiếng nói giả mạo trên tệp âm thanh (chạy ngoại tuyến trên CPU).",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Đường dẫn một hoặc nhiều tệp âm thanh (.wav, .flac, .ogg, .mp3).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Ghi đè model_id trong registry (tùy chọn, mặc định chọn X1 có dev_eer nhỏ nhất).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        audio_config = load_demo_audio_config()
        model, model_info = load_demo_model(model_id=args.model_id, log_stream=sys.stderr)
        results = [
            predict_file(
                Path(file_path),
                model,
                model_info,
                audio_config=audio_config,
            )
            for file_path in args.files
        ]
    except Exception as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1

    payload = results[0] if len(results) == 1 else results
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
