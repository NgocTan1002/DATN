"""Máy chủ web cục bộ (127.0.0.1) cho chương trình minh họa phát hiện tiếng nói giả mạo."""

from __future__ import annotations

import argparse
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Sequence

from app.inference import (
    DEFAULT_AUDIO_CONFIG_PATH,
    DemoAudioConfig,
    DemoModelInfo,
    MAX_DURATION_S,
    ROOT,
    SUPPORTED_EXTENSIONS,
    load_demo_audio_config,
    load_demo_model,
    predict_file,
    reject_closed_test_path,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            encoding = (getattr(stream, "encoding", None) or "").lower().replace("_", "-")
            if encoding != "utf-8":
                reconfigure(encoding="utf-8")


def _extract_uploaded_audio(content_type: str, body: bytes, fallback_name: str | None = None) -> tuple[str, bytes]:
    """Tách tên tệp và dữ liệu âm thanh từ multipart/form-data hoặc thân raw."""
    lower_ct = content_type.lower()
    if "multipart/form-data" in lower_ct:
        raw_message = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
            + body
        )
        msg = BytesParser(policy=email_default_policy).parsebytes(raw_message)
        if not msg.is_multipart():
            raise ValueError("Yêu cầu multipart/form-data không hợp lệ.")
        for part in msg.iter_parts():
            if part.get_param("name", header="content-disposition") == "file":
                filename = part.get_filename() or "upload.wav"
                payload = part.get_payload(decode=True)
                if payload is None or len(payload) == 0:
                    raise ValueError("Tệp tải lên bị rỗng.")
                return Path(filename).name, payload
        raise ValueError("Không tìm thấy trường 'file' trong biểu mẫu tải lên.")

    if not body:
        raise ValueError("Dữ liệu tải lên bị rỗng.")
    filename = Path(fallback_name or "upload.wav").name
    return filename, body


class DemoApplication:
    """Trạng thái dùng chung của máy chủ demo (model nạp một lần khi khởi động)."""

    def __init__(
        self,
        model: Any,
        model_info: DemoModelInfo,
        audio_config: DemoAudioConfig,
        index_html_path: Path = STATIC_INDEX_PATH,
    ) -> None:
        self.model = model
        self.model_info = model_info
        self.audio_config = audio_config
        self.index_html_path = index_html_path
        self._lock = threading.Lock()

    def info_payload(self) -> dict[str, Any]:
        try:
            reg_display = self.model_info.registry_path.relative_to(ROOT).as_posix()
        except ValueError:
            reg_display = str(self.model_info.registry_path)
        return {
            "model_id": self.model_info.model_id,
            "family": self.model_info.family,
            "dev_eer": float(self.model_info.dev_eer),
            "threshold": float(self.model_info.decision_threshold),
            "registry": reg_display,
            "window_seconds": float(self.audio_config.window_seconds),
            "hop_seconds": float(self.audio_config.hop_seconds),
            "target_sample_rate": int(self.audio_config.target_sample_rate),
            "max_duration_s": float(MAX_DURATION_S),
            "max_upload_mb": int(MAX_UPLOAD_BYTES // (1024 * 1024)),
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        }

    def predict_bytes(self, filename: str, payload: bytes) -> dict[str, Any]:
        reject_closed_test_path(filename)
        safe_name = Path(filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            supported_list = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Định dạng tệp '{suffix or '(không có đuôi)'}' không được hỗ trợ. "
                f"Chỉ hỗ trợ: {supported_list}."
            )

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="demo_upload_",
                suffix=suffix,
                delete=False,
            ) as tmp:
                tmp.write(payload)
                temp_path = Path(tmp.name)

            with self._lock:
                result = predict_file(
                    temp_path,
                    self.model,
                    self.model_info,
                    audio_config=self.audio_config,
                )
            result["file"] = safe_name
            return result
        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass


def make_handler(app: DemoApplication) -> type[BaseHTTPRequestHandler]:
    """Tạo lớp HTTP handler gắn với DemoApplication."""

    class DemoRequestHandler(BaseHTTPRequestHandler):
        server_version = "DoAnTTNTDemo/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Ghi log gọn ra stderr, không rò rỉ dữ liệu nhạy cảm.
            sys.stderr.write(f"[HTTP] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: HTTPStatus, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": f"Không tìm thấy giao diện web: {path}"},
                )
                return
            content = path.read_bytes()
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route in {"/", "/index.html"}:
                self._send_html(app.index_html_path)
                return
            if route == "/api/info":
                self._send_json(HTTPStatus.OK, app.info_payload())
                return
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": f"Không tìm thấy đường dẫn: {route}"},
            )

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route != "/api/predict":
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": f"Không hỗ trợ POST tới: {route}"},
                )
                return

            content_length_raw = self.headers.get("Content-Length")
            if content_length_raw is None:
                self._send_json(
                    HTTPStatus.LENGTH_REQUIRED,
                    {"error": "Thiếu header Content-Length."},
                )
                return
            try:
                content_length = int(content_length_raw)
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Content-Length không hợp lệ."},
                )
                return

            if content_length <= 0:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Thân yêu cầu bị rỗng."},
                )
                return
            if content_length > MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {
                        "error": (
                            f"Kích thước tệp vượt quá giới hạn tối đa "
                            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                        )
                    },
                )
                return

            body = self.rfile.read(content_length)
            if len(body) > MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {
                        "error": (
                            f"Kích thước tệp vượt quá giới hạn tối đa "
                            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                        )
                    },
                )
                return

            content_type = self.headers.get("Content-Type", "")
            fallback_name = self.headers.get("X-Filename")
            try:
                filename, payload = _extract_uploaded_audio(
                    content_type,
                    body,
                    fallback_name=fallback_name,
                )
                result = app.predict_bytes(filename, payload)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Lỗi khi phân tích âm thanh: {exc}"},
                )
                return

            self._send_json(HTTPStatus.OK, result)

    return DemoRequestHandler


def create_server(
    *,
    port: int = DEFAULT_PORT,
    model_id: str | None = None,
    audio_config_path: Path = DEFAULT_AUDIO_CONFIG_PATH,
) -> tuple[ThreadingHTTPServer, DemoApplication]:
    """Khởi tạo model và đối tượng ThreadingHTTPServer bind cố định 127.0.0.1."""
    audio_config = load_demo_audio_config(audio_config_path)
    model, model_info = load_demo_model(model_id=model_id, log_stream=sys.stdout)
    app = DemoApplication(model, model_info, audio_config)
    server = ThreadingHTTPServer((DEFAULT_HOST, port), make_handler(app))
    return server, app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.server",
        description="Khởi chạy máy chủ web cục bộ (127.0.0.1) cho demo phát hiện tiếng nói giả mạo.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Cổng lắng nghe trên 127.0.0.1 (mặc định: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Ghi đè model_id trong registry (tùy chọn).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.port <= 0 or args.port > 65535:
        print("Lỗi: --port phải nằm trong khoảng 1..65535.", file=sys.stderr)
        return 1

    try:
        server, _ = create_server(port=args.port, model_id=args.model_id)
    except Exception as exc:
        print(f"Lỗi khởi động máy chủ demo: {exc}", file=sys.stderr)
        return 1

    print(
        f"[DEMO] Máy chủ đang chạy tại http://{DEFAULT_HOST}:{args.port} (Ctrl+C để dừng)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DEMO] Đang dừng máy chủ...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
