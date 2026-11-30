#!/usr/bin/env python3
"""Runner chấm điểm XLS-R trên Kaggle T4 (KAGGLE-EVAL-01); chỉ dùng thư viện chuẩn trước bootstrap."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import venv

EMBEDDED_EVAL_CONFIG_RAW = """
# EVAL_CONFIG_BEGIN
# EVAL_CONFIG_END
"""

CONFIG_BEGIN_MARKER = "# EVAL_CONFIG_BEGIN"
CONFIG_END_MARKER = "# EVAL_CONFIG_END"
MAX_FALLBACK_COPY_BYTES = 64 * 1024 * 1024  # 64 MiB
DATASET_IGNORED_FILES: frozenset[str] = frozenset({"dataset-metadata.json", "bundle_manifest.json"})
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
B0_FAMILIES: frozenset[str] = frozenset({"B0-v2", "B0-v2-scale2"})
OFFLINE_PACKAGES: tuple[str, ...] = (
    "transformers==4.57.6",
    "huggingface-hub==0.36.2",
    "tokenizers==0.22.2",
)


def configure_console_encoding() -> None:
    """Bảo đảm stdout/stderr dùng UTF-8 khi chạy trên Windows hoặc Kaggle."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def sha256_file(path: Path) -> str:
    """Tính SHA-256 của file bằng hashlib theo từng khối 1 MiB."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    """Ghi JSON nguyên tử trong phạm vi thư mục đích."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def safe_relpath(value: Any, label: str, *, allow_empty: bool = False) -> PurePosixPath:
    """Chuẩn hóa đường dẫn tương đối an toàn (cấm tuyệt đối, ổ đĩa Windows, '..' và '.')."""
    if not isinstance(value, str):
        raise ValueError(f"{label} phải là chuỗi đường dẫn tương đối.")
    stripped = value.strip()
    if not stripped:
        if allow_empty:
            return PurePosixPath(".")
        raise ValueError(f"{label} không được rỗng.")
    normalized = stripped.replace("\\", "/")
    if normalized.startswith("/") or WINDOWS_DRIVE_RE.match(normalized) is not None:
        raise ValueError(f"{label} phải là đường dẫn tương đối, không được là đường dẫn tuyệt đối: {value}")
    rel = PurePosixPath(normalized)
    if rel.is_absolute() or not rel.parts:
        raise ValueError(f"{label} không hợp lệ: {value}")
    if ".." in rel.parts or "." in rel.parts:
        raise ValueError(f"{label} không được chứa '..' hoặc '.': {value}")
    return rel


def is_b0_model_id(model_id: str) -> bool:
    """Nhận diện model_id thuộc họ B0-v2 / B0-v2-scale2 (B0 chỉ chấm CPU)."""
    lowered = model_id.strip().lower()
    return lowered.startswith("b0-v2") or lowered.startswith("scale2-b0-v2") or "-b0-v2-" in lowered


def extract_embedded_config(source_text: str) -> dict[str, Any] | None:
    """Trích cấu hình JSON nhúng giữa hai dòng đánh dấu # EVAL_CONFIG_BEGIN và # EVAL_CONFIG_END."""
    lines = source_text.splitlines()
    begin_indices = [idx for idx, line in enumerate(lines) if line.strip() == CONFIG_BEGIN_MARKER]
    end_indices = [idx for idx, line in enumerate(lines) if line.strip() == CONFIG_END_MARKER]
    if not begin_indices and not end_indices:
        return None
    if len(begin_indices) != 1 or len(end_indices) != 1 or begin_indices[0] >= end_indices[0]:
        raise ValueError("Dòng đánh dấu cấu hình nhúng (# EVAL_CONFIG_BEGIN / # EVAL_CONFIG_END) không hợp lệ.")
    body = "\n".join(lines[begin_indices[0] + 1 : end_indices[0]]).strip()
    if not body:
        return None
    try:
        loaded = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Cấu hình nhúng không phải JSON hợp lệ: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("Cấu hình nhúng phải là JSON object.")
    return loaded


def load_eval_config(config_path: Path | None, runner_path: Path | None = None) -> dict[str, Any]:
    """Đọc cấu hình theo thứ tự: JSON nhúng trong script trước, sau đó --config."""
    target_runner = Path(__file__).resolve() if runner_path is None else runner_path
    if target_runner.is_file():
        embedded = extract_embedded_config(target_runner.read_text(encoding="utf-8"))
        if embedded is not None:
            return embedded
    if config_path is None:
        raise ValueError("Thiếu cấu hình: không có cấu hình nhúng và chưa truyền --config.")
    if not config_path.is_file():
        raise ValueError(f"Không tìm thấy file cấu hình: {config_path}")
    try:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File cấu hình không phải JSON hợp lệ: {config_path}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("File cấu hình phải là JSON object.")
    return loaded


def _require_non_empty_str(mapping: Mapping[str, Any], key: str, label: str | None = None) -> str:
    value = mapping.get(key)
    name = label or key
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Thiếu hoặc rỗng trường bắt buộc '{name}'.")
    return value.strip()


def _validate_dataset_ref(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Thiếu hoặc rỗng tên dataset '{label}'.")
    cleaned = value.strip()
    if ".." in cleaned or "\\" in cleaned or cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError(f"Tên dataset '{label}' không hợp lệ: {value}")
    parts = cleaned.split("/")
    if len(parts) > 2 or any(not part for part in parts):
        raise ValueError(f"Tên dataset '{label}' phải có dạng <slug> hoặc <owner>/<slug>: {value}")
    return cleaned


def validate_eval_config(config: Mapping[str, Any], *, visible_gpu_count: int | None = None) -> dict[str, Any]:
    """Kiểm mọi ràng buộc cấu hình theo KAGGLE-EVAL-01 bước 3a."""
    if config.get("schema_version") != 1:
        raise ValueError("Cấu hình phải có schema_version == 1.")
    split = config.get("split")
    if split not in ("dev", "test"):
        raise ValueError("Trường 'split' chỉ chấp nhận 'dev' hoặc 'test'.")

    _validate_dataset_ref(config.get("source_dataset"), "source_dataset")
    bundle_sha = _require_non_empty_str(config, "bundle_manifest_sha256")
    if not HEX64_RE.fullmatch(bundle_sha):
        raise ValueError("Trường 'bundle_manifest_sha256' phải là chuỗi SHA-256 gồm 64 ký tự hex thường.")

    permit = config.get("permit")
    if not isinstance(permit, dict):
        if split == "test":
            raise ValueError("split == 'test' bắt buộc phải có cấu hình 'permit'.")
        raise ValueError("Thiếu đối tượng 'permit' trong cấu hình.")
    _validate_dataset_ref(permit.get("dataset"), "permit.dataset")
    permit_rel = safe_relpath(permit.get("file"), "permit.file")
    if split == "dev" and "closed_test" in permit_rel.as_posix().lower():
        raise ValueError("split == 'dev' cấm tham chiếu đường dẫn chứa 'closed_test' trong permit.file.")

    limit = config.get("limit")
    if split == "test" and limit is not None:
        raise ValueError("split == 'test' từ chối tham số 'limit'.")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("Tham số 'limit' phải là số nguyên dương hoặc null.")

    safe_relpath(config.get("registry"), "registry")
    safe_relpath(config.get("config"), "config")
    safe_relpath(config.get("output_subdir", "out"), "output_subdir")

    ckpt_datasets = config.get("checkpoint_datasets")
    if not isinstance(ckpt_datasets, list) or not ckpt_datasets:
        raise ValueError("Trường 'checkpoint_datasets' phải là danh sách không rỗng.")
    for idx, ds in enumerate(ckpt_datasets):
        _validate_dataset_ref(ds, f"checkpoint_datasets[{idx}]")

    if not isinstance(config.get("reference_in_checkpoint_dataset"), bool):
        raise ValueError("Trường 'reference_in_checkpoint_dataset' phải là boolean.")

    data_links = config.get("data_links")
    if not isinstance(data_links, list) or not data_links:
        raise ValueError("Trường 'data_links' phải là danh sách không rỗng.")
    seen_link_names: set[str] = set()
    for idx, item in enumerate(data_links):
        if not isinstance(item, dict):
            raise ValueError(f"data_links[{idx}] phải là JSON object.")
        _validate_dataset_ref(item.get("dataset"), f"data_links[{idx}].dataset")
        subpath_rel = safe_relpath(item.get("subpath"), f"data_links[{idx}].subpath")
        link_as_rel = safe_relpath(item.get("link_as"), f"data_links[{idx}].link_as")
        if split == "dev" and (
            "closed_test" in subpath_rel.as_posix().lower() or "closed_test" in link_as_rel.as_posix().lower()
        ):
            raise ValueError("split == 'dev' cấm trỏ data_links tới tên chứa 'closed_test'.")
        if link_as_rel.as_posix() in seen_link_names:
            raise ValueError(f"Trùng link_as trong data_links: {link_as_rel}")
        seen_link_names.add(link_as_rel.as_posix())

    manifest_file = config.get("manifest_file")
    if not isinstance(manifest_file, dict):
        raise ValueError("Thiếu đối tượng 'manifest_file' trong cấu hình.")
    _validate_dataset_ref(manifest_file.get("dataset"), "manifest_file.dataset")
    manifest_subpath = safe_relpath(manifest_file.get("subpath"), "manifest_file.subpath")
    manifest_link_as = safe_relpath(manifest_file.get("link_as"), "manifest_file.link_as")
    if split == "dev" and (
        "closed_test" in manifest_subpath.as_posix().lower() or "closed_test" in manifest_link_as.as_posix().lower()
    ):
        raise ValueError("split == 'dev' cấm trỏ manifest_file tới tên chứa 'closed_test'.")
    expected_manifest_name = f"closed_{split}_full_v1.csv"
    if manifest_link_as.as_posix() != expected_manifest_name:
        raise ValueError(f"manifest_file.link_as phải đúng bằng '{expected_manifest_name}', nhận '{manifest_link_as}'.")

    weights = config.get("weights")
    if not isinstance(weights, dict):
        raise ValueError("Thiếu đối tượng 'weights' trong cấu hình.")
    _validate_dataset_ref(weights.get("dataset"), "weights.dataset")
    if weights.get("subpath") is not None:
        safe_relpath(weights.get("subpath"), "weights.subpath", allow_empty=True)

    offline_deps = config.get("offline_deps")
    if not isinstance(offline_deps, dict):
        raise ValueError("Thiếu đối tượng 'offline_deps' trong cấu hình.")
    _validate_dataset_ref(offline_deps.get("dataset"), "offline_deps.dataset")

    expect_gpu = config.get("expect_gpu_substring", "T4")
    if not isinstance(expect_gpu, str) or not expect_gpu.strip():
        raise ValueError("Trường 'expect_gpu_substring' phải là chuỗi không rỗng.")

    assignments = config.get("assignments")
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError("Trường 'assignments' phải là ánh xạ GPU không rỗng.")
    seen_models: set[str] = set()
    for gpu_key, model_list in assignments.items():
        if not isinstance(gpu_key, str) or not gpu_key.isdigit():
            raise ValueError(f"Khóa GPU trong assignments phải là chuỗi chỉ số không âm ('0', '1', ...): {gpu_key!r}")
        if not isinstance(model_list, list) or not model_list:
            raise ValueError(f"Danh sách mô hình trên GPU '{gpu_key}' không được rỗng.")
        for mid in model_list:
            if not isinstance(mid, str) or not mid.strip():
                raise ValueError(f"model_id trên GPU '{gpu_key}' phải là chuỗi không rỗng.")
            if is_b0_model_id(mid):
                raise ValueError(f"Từ chối mô hình họ B0 trên Kaggle GPU (B0 chỉ chấm CPU): {mid}")
            if mid in seen_models:
                raise ValueError(f"model_id bị trùng lặp trong assignments: {mid}")
            seen_models.add(mid)

    if visible_gpu_count is not None and len(assignments) > visible_gpu_count:
        raise ValueError(
            f"Số GPU cần trong assignments ({len(assignments)}) vượt quá số GPU nhìn thấy ({visible_gpu_count})."
        )

    conditions = config.get("conditions")
    if conditions is not None:
        if not isinstance(conditions, list) or not conditions or not all(isinstance(c, str) and c.strip() for c in conditions):
            raise ValueError("Trường 'conditions' nếu khai báo phải là danh sách chuỗi không rỗng.")
        if len(set(conditions)) != len(conditions):
            raise ValueError("Trường 'conditions' không được chứa điều kiện trùng lặp.")

    return dict(config)


def dataset_slug(dataset_ref: str) -> str:
    """Tách phần slug từ <owner>/<slug> hoặc giữ nguyên <slug>."""
    validated = _validate_dataset_ref(dataset_ref, "dataset_ref")
    return validated.split("/", maxsplit=1)[-1]


def find_dataset_root(input_root: Path, dataset_ref: str) -> Path:
    """Tìm mount dataset trong input_root theo slug trực tiếp rồi rglob duy nhất."""
    slug = dataset_slug(dataset_ref)
    expected = input_root / slug
    if expected.is_dir():
        return expected
    if not input_root.exists():
        raise RuntimeError(f"Không tìm thấy thư mục input-root: {input_root}")
    candidates = sorted(path for path in input_root.rglob(slug) if path.is_dir())
    if not candidates:
        raise RuntimeError(f"Thiếu dataset đầu vào '{dataset_ref}' trong {input_root}.")
    if len(candidates) > 1:
        raise RuntimeError(f"Đường dẫn dataset '{dataset_ref}' không duy nhất trong {input_root}: {candidates}")
    return candidates[0]


def verify_source_bundle(
    source_root: Path,
    expected_manifest_sha256: str,
    config: Mapping[str, Any],
    *,
    dst_tree: Path | None = None,
) -> dict[str, Any]:
    """Kiểm eval_manifest.json, băm toàn bộ file trong source bundle và tùy chọn sao chép sang dst_tree."""
    manifest_path = source_root / "eval_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Thiếu eval_manifest.json trong source dataset: {source_root}")
    actual_manifest_sha = sha256_file(manifest_path)
    if actual_manifest_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"SHA-256 của eval_manifest.json không khớp cấu hình: {actual_manifest_sha} != {expected_manifest_sha256}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Không thể đọc eval_manifest.json: {manifest_path}") from exc
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list) or not files:
        raise RuntimeError("eval_manifest.json thiếu danh sách 'files' hợp lệ.")

    source_resolved = source_root.resolve()
    expected_paths: set[str] = set()
    verified_files: list[tuple[PurePosixPath, Path]] = []
    for item in files:
        if not isinstance(item, dict):
            raise RuntimeError("eval_manifest.json chứa mục file không hợp lệ.")
        rel = safe_relpath(item.get("path"), "eval_manifest.files[].path")
        expected_hash = item.get("sha256")
        if not isinstance(expected_hash, str) or not HEX64_RE.fullmatch(expected_hash):
            raise RuntimeError(f"eval_manifest.json thiếu sha256 hợp lệ cho {rel}.")
        rel_posix = rel.as_posix()
        if rel_posix in expected_paths:
            raise RuntimeError(f"eval_manifest.json bị lặp đường dẫn: {rel_posix}")
        candidate = (source_resolved / Path(*rel.parts)).resolve()
        try:
            candidate.relative_to(source_resolved)
        except ValueError as exc:
            raise RuntimeError(f"Đường dẫn thoát khỏi source bundle: {rel_posix}") from exc
        if not candidate.is_file():
            raise RuntimeError(f"Thiếu file trong source bundle: {rel_posix}")
        expected_bytes = item.get("bytes")
        if expected_bytes is not None and candidate.stat().st_size != int(expected_bytes):
            raise RuntimeError(f"Kích thước file không khớp manifest: {rel_posix}")
        if sha256_file(candidate) != expected_hash:
            raise RuntimeError(f"SHA-256 file trong source bundle không khớp: {rel_posix}")
        expected_paths.add(rel_posix)
        verified_files.append((rel, candidate))

    actual_paths = {
        path.relative_to(source_resolved).as_posix()
        for path in source_resolved.rglob("*")
        if path.is_file() and path.relative_to(source_resolved).as_posix() not in ({"eval_manifest.json"} | DATASET_IGNORED_FILES)
    }
    if actual_paths != expected_paths:
        extra = sorted(actual_paths - expected_paths)
        missing = sorted(expected_paths - actual_paths)
        raise RuntimeError(f"Danh sách file source không khớp eval_manifest.json (thừa={extra}, thiếu={missing}).")

    reg_rel = safe_relpath(config["registry"], "registry").as_posix()
    cfg_rel = safe_relpath(config["config"], "config").as_posix()
    if reg_rel not in expected_paths:
        raise RuntimeError(f"Registry '{reg_rel}' không có trong source bundle.")
    if cfg_rel not in expected_paths:
        raise RuntimeError(f"Config '{cfg_rel}' không có trong source bundle.")

    registry_payload = json.loads((source_resolved / reg_rel).read_text(encoding="utf-8"))
    by_id = {entry["model_id"]: entry for entry in registry_payload.get("entries", []) if isinstance(entry, dict)}
    assigned_models = [mid for mids in config["assignments"].values() for mid in mids]
    for mid in assigned_models:
        if mid not in by_id:
            raise ValueError(f"Mô hình '{mid}' không tồn tại trong registry '{reg_rel}'.")
        if by_id[mid].get("family") in B0_FAMILIES:
            raise ValueError(f"Từ chối mô hình họ B0 trong registry ({by_id[mid].get('family')}): {mid}")

    if dst_tree is not None:
        if dst_tree.exists():
            raise RuntimeError(f"Thư mục src_tree đã tồn tại, từ chối ghi đè: {dst_tree}")
        for rel, src_file in verified_files:
            target = dst_tree / Path(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, target)

    return {"manifest": manifest, "manifest_sha256": actual_manifest_sha, "registry": registry_payload}


def build_offline_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Tạo biến môi trường offline giống bootstrap của runner huấn luyện W."""
    source = os.environ if base_env is None else base_env
    return dict(
        source,
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        USE_TF="0",
        USE_FLAX="0",
    )


def _venv_python_path(env_dir: Path) -> Path:
    posix_py = env_dir / "bin" / "python"
    if posix_py.exists():
        return posix_py
    win_py = env_dir / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    raise RuntimeError(f"Không tìm thấy trình thông dịch Python trong venv: {env_dir}")


def locate_offline_manifest(offline_root: Path) -> Path:
    """Tìm duy nhất offline_manifest.json trong dataset offline_deps."""
    direct = offline_root / "offline_manifest.json"
    if direct.is_file():
        return direct
    found = sorted(offline_root.rglob("offline_manifest.json"))
    if len(found) != 1:
        raise RuntimeError(f"Không xác định duy nhất offline_manifest.json trong {offline_root}.")
    return found[0]


def verify_offline_deps(offline_root: Path) -> Path:
    """Kiểm bytes + SHA-256 từng file theo offline_manifest.json của bộ cài offline."""
    manifest_path = locate_offline_manifest(offline_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or not files:
        raise RuntimeError(f"offline_manifest.json không hợp lệ: {manifest_path}")
    base = manifest_path.parent
    for name, item in files.items():
        rel = safe_relpath(name, "offline_manifest.files")
        file_path = base / Path(*rel.parts)
        if not file_path.is_file():
            raise RuntimeError(f"Thiếu file gói cài offline: {name}")
        if file_path.stat().st_size != item["bytes"] or sha256_file(file_path) != item["sha256"]:
            raise RuntimeError(f"Checksum gói offline không khớp: {name}")
    return base


def bootstrap_offline_env(offline_root: Path, working_root: Path, *, env: Mapping[str, str] | None = None) -> Path:
    """Tái sử dụng đúng cơ chế bootstrap venv + pip --no-index từ W/.kaggle/xlsr-d028/bootstrap.py."""
    base = verify_offline_deps(offline_root)
    wheels_dir = base / "wheels"
    if not wheels_dir.is_dir():
        raise RuntimeError(f"Thiếu thư mục wheels trong bộ cài offline: {wheels_dir}")
    target = working_root / ".xlsr-offline-env"
    if target.exists():
        raise RuntimeError(f"Không ghi đè môi trường offline đã có: {target}")

    run_env = build_offline_env(env)
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(target)
    venv_python = _venv_python_path(target)

    probe_code = (
        "import json, torch, importlib.metadata as m; "
        "print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, numpy=m.version('numpy'))))"
    )
    before = subprocess.check_output([sys.executable, "-c", probe_code], env=run_env, text=True)
    pip_cmd = [
        sys.executable,
        "-m",
        "pip",
        "--python",
        str(venv_python),
        "install",
        "--no-index",
        "--find-links",
        str(wheels_dir),
        *OFFLINE_PACKAGES,
    ]
    installed = subprocess.run(pip_cmd, env=run_env, check=False)
    if installed.returncode != 0:
        raise RuntimeError(f"Cài thư viện offline lỗi mã {installed.returncode}.")
    after = subprocess.check_output([str(venv_python), "-c", probe_code], env=run_env, text=True)
    if before != after:
        raise RuntimeError(f"PyTorch/CUDA/NumPy đã thay đổi sau cài offline: {before!r} != {after!r}")
    return venv_python


def probe_runtime_environment(
    venv_python: Path,
    assignments: Mapping[str, Sequence[str]],
    expect_gpu_substring: str,
    *,
    env: Mapping[str, str] | None = None,
    probe_fn: Callable[[Path, Mapping[str, str]], dict[str, Any]] | None = None,
    nvidia_smi_fn: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Kiểm phiên bản thư viện, đếm GPU, chạy nvidia-smi và assert tên GPU chứa expect_gpu_substring."""
    probe_env = build_offline_env(env)
    probe_env.pop("CUDA_VISIBLE_DEVICES", None)

    if probe_fn is not None:
        info = probe_fn(venv_python, probe_env)
    else:
        code = (
            "import json, torch, numpy, transformers; "
            "count = torch.cuda.device_count() if torch.cuda.is_available() else 0; "
            "names = [torch.cuda.get_device_name(i) for i in range(count)]; "
            "print(json.dumps({'torch': torch.__version__, 'cuda': str(torch.version.cuda), "
            "'numpy': numpy.__version__, 'transformers': transformers.__version__, "
            "'gpu_count': count, 'gpu_names': names}))"
        )
        raw = subprocess.check_output([str(venv_python), "-c", code], env=probe_env, text=True)
        info = json.loads(raw)

    if nvidia_smi_fn is not None:
        smi_text = nvidia_smi_fn()
    else:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        smi_text = (smi.stdout or smi.stderr or "").strip()

    gpu_count = int(info.get("gpu_count", 0))
    gpu_names = list(info.get("gpu_names", []))
    if len(assignments) > gpu_count:
        raise RuntimeError(f"Cần {len(assignments)} GPU nhưng chỉ phát hiện {gpu_count} GPU CUDA khả dụng.")
    for gpu_key in sorted(assignments, key=int):
        idx = int(gpu_key)
        if idx < 0 or idx >= gpu_count or idx >= len(gpu_names):
            raise RuntimeError(f"Chỉ số GPU '{gpu_key}' không khả dụng (gpu_count={gpu_count}).")
        name = str(gpu_names[idx])
        if expect_gpu_substring not in name:
            raise RuntimeError(f"GPU {idx} ('{name}') không chứa chuỗi bắt buộc '{expect_gpu_substring}'.")

    result = {
        "versions": {
            "torch": str(info.get("torch")),
            "cuda": str(info.get("cuda")),
            "numpy": str(info.get("numpy")),
            "transformers": str(info.get("transformers")),
        },
        "gpu_count": gpu_count,
        "gpu_names": gpu_names,
        "nvidia_smi": smi_text,
    }
    print(json.dumps({"event": "runtime_verified", **result}, ensure_ascii=False), flush=True)
    return result


def _copy_small_file(src: Path, dst: Path) -> None:
    size = src.stat().st_size
    if size >= MAX_FALLBACK_COPY_BYTES:
        raise RuntimeError(
            f"Không thể tạo symlink và file >= 64 MiB ({size} byte), từ chối sao chép tự động: {src}"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def link_or_copy_small(src: Path, dst: Path) -> str:
    """Tạo symlink tới src; nếu lỗi symlink chỉ cho phép sao chép file < 64 MiB."""
    if not src.exists():
        raise RuntimeError(f"Thiếu đường dẫn nguồn để liên kết: {src}")
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f"Đích liên kết đã tồn tại, từ chối ghi đè: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
        return "symlink"
    except OSError:
        if src.is_file():
            _copy_small_file(src, dst)
            return "copy_small"
        if src.is_dir():
            files = [p for p in src.rglob("*") if p.is_file()]
            for item in files:
                if item.stat().st_size >= MAX_FALLBACK_COPY_BYTES:
                    raise RuntimeError(
                        f"Không thể tạo symlink cho thư mục {src} và có file >= 64 MiB ({item}); dừng."
                    )
            dst.mkdir(parents=True, exist_ok=True)
            for item in files:
                rel = item.relative_to(src)
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
            return "copy_small_dir"
        raise


def stage_data_root(
    config: Mapping[str, Any],
    input_roots: Mapping[str, Path],
    data_root: Path,
) -> dict[str, Any]:
    """Dựng <working-root>/data_root gồm data_links, manifest_file (.csv) và wav2vec2-xls-r-300m."""
    data_root.mkdir(parents=True, exist_ok=True)
    actions: list[dict[str, str]] = []
    for item in config["data_links"]:
        src_root = input_roots[item["dataset"]]
        subpath = safe_relpath(item["subpath"], "data_links.subpath")
        link_as = safe_relpath(item["link_as"], "data_links.link_as")
        src = src_root / Path(*subpath.parts)
        dst = data_root / Path(*link_as.parts)
        mode = link_or_copy_small(src, dst)
        actions.append({"kind": "data_link", "src": str(src), "dst": str(dst), "mode": mode})

    mf = config["manifest_file"]
    mf_src = input_roots[mf["dataset"]] / Path(*safe_relpath(mf["subpath"], "manifest_file.subpath").parts)
    if not mf_src.is_file():
        raise RuntimeError(f"Thiếu file manifest nguồn: {mf_src}")
    mf_dst = data_root / Path(*safe_relpath(mf["link_as"], "manifest_file.link_as").parts)
    _copy_small_file(mf_src, mf_dst)
    actions.append({"kind": "manifest_file", "src": str(mf_src), "dst": str(mf_dst), "mode": "copy"})

    weights_cfg = config["weights"]
    weights_root = input_roots[weights_cfg["dataset"]]
    sub_raw = weights_cfg.get("subpath")
    weights_src = (
        weights_root / Path(*safe_relpath(sub_raw, "weights.subpath").parts)
        if isinstance(sub_raw, str) and sub_raw.strip() and sub_raw.strip() != "."
        else weights_root
    )
    weights_dst = data_root / "wav2vec2-xls-r-300m"
    w_mode = link_or_copy_small(weights_src, weights_dst)
    actions.append({"kind": "weights", "src": str(weights_src), "dst": str(weights_dst), "mode": w_mode})
    return {"data_root": str(data_root), "actions": actions}


def stage_checkpoint_root(
    checkpoint_datasets: Sequence[str],
    input_roots: Mapping[str, Path],
    ckpt_root: Path,
) -> dict[str, Any]:
    """Hợp nhất các dataset checkpoint vào <working-root>/ckpt_root theo đường dẫn tương đối."""
    ckpt_root.mkdir(parents=True, exist_ok=True)
    seen_relpaths: dict[str, Path] = {}
    linked_count = 0
    for ds_ref in checkpoint_datasets:
        ds_root = input_roots[ds_ref].resolve()
        for src in sorted(p for p in ds_root.rglob("*") if p.is_file()):
            rel_posix = src.relative_to(ds_root).as_posix()
            if rel_posix in DATASET_IGNORED_FILES:
                continue
            rel = safe_relpath(rel_posix, f"checkpoint_dataset({ds_ref})")
            key = rel.as_posix()
            if key in seen_relpaths:
                raise RuntimeError(f"Đường dẫn checkpoint bị trùng giữa các dataset: {key}")
            seen_relpaths[key] = src
            dst = ckpt_root / Path(*rel.parts)
            link_or_copy_small(src, dst)
            linked_count += 1
    return {"ckpt_root": str(ckpt_root), "files_linked": linked_count}


def resolve_input_roots(config: Mapping[str, Any], input_root: Path) -> dict[str, Path]:
    """Xác định thư mục mount cho mọi dataset tham chiếu trong cấu hình."""
    refs: list[str] = [
        config["source_dataset"],
        config["permit"]["dataset"],
        *config["checkpoint_datasets"],
        *(item["dataset"] for item in config["data_links"]),
        config["manifest_file"]["dataset"],
        config["weights"]["dataset"],
        config["offline_deps"]["dataset"],
    ]
    roots: dict[str, Path] = {}
    for ref in refs:
        if ref not in roots:
            roots[ref] = find_dataset_root(input_root, ref)
    return roots


def verify_plan_only_inputs(config: Mapping[str, Any], input_roots: Mapping[str, Path]) -> None:
    """Ở chế độ --plan-only chỉ kiểm sự tồn tại (không băm file lớn) của các đầu vào."""
    permit_rel = safe_relpath(config["permit"]["file"], "permit.file")
    permit_path = input_roots[config["permit"]["dataset"]] / Path(*permit_rel.parts)
    if not permit_path.is_file():
        raise RuntimeError(f"Thiếu file cấp phép: {permit_path}")
    for ds_ref in config["checkpoint_datasets"]:
        if not input_roots[ds_ref].is_dir():
            raise RuntimeError(f"Thiếu thư mục checkpoint dataset: {input_roots[ds_ref]}")
    for item in config["data_links"]:
        target = input_roots[item["dataset"]] / Path(*safe_relpath(item["subpath"], "data_links.subpath").parts)
        if not target.exists():
            raise RuntimeError(f"Thiếu dữ liệu data_links: {target}")
    mf = config["manifest_file"]
    mf_path = input_roots[mf["dataset"]] / Path(*safe_relpath(mf["subpath"], "manifest_file.subpath").parts)
    if not mf_path.is_file():
        raise RuntimeError(f"Thiếu file manifest: {mf_path}")
    weights_cfg = config["weights"]
    weights_root = input_roots[weights_cfg["dataset"]]
    sub_raw = weights_cfg.get("subpath")
    weights_dir = (
        weights_root / Path(*safe_relpath(sub_raw, "weights.subpath").parts)
        if isinstance(sub_raw, str) and sub_raw.strip() and sub_raw.strip() != "."
        else weights_root
    )
    if not (weights_dir / "pytorch_model.bin").is_file():
        raise RuntimeError(f"Thiếu pytorch_model.bin trong thư mục trọng số: {weights_dir}")
    offline_manifest = locate_offline_manifest(input_roots[config["offline_deps"]["dataset"]])
    if not (offline_manifest.parent / "wheels").is_dir():
        raise RuntimeError(f"Thiếu thư mục wheels trong bộ cài offline: {offline_manifest.parent}")


def build_eval_command(
    *,
    python_exe: str,
    src_tree: Path,
    permit_path: Path,
    config_rel: str,
    registry_rel: str,
    data_root: Path,
    ckpt_root: Path,
    reference_root: Path,
    output_dir: Path,
    models: Sequence[str],
    conditions: Sequence[str] | None,
    limit: int | None,
) -> list[str]:
    """Dựng lệnh gọi scripts/evaluate_full_split.py đúng mẫu bước 3g."""
    cmd = [
        python_exe,
        str(src_tree / Path(*safe_relpath( "scripts/evaluate_full_split.py", "evaluator").parts)),
        "--permit",
        str(permit_path),
        "--config",
        str(src_tree / Path(*safe_relpath(config_rel, "config").parts)),
        "--registry",
        str(src_tree / Path(*safe_relpath(registry_rel, "registry").parts)),
        "--data-root",
        str(data_root),
        "--checkpoint-root",
        str(ckpt_root),
        "--weights-dir",
        str(data_root / "wav2vec2-xls-r-300m"),
        "--reference-root",
        str(reference_root),
        "--device",
        "cuda",
        "--output-dir",
        str(output_dir),
        "--models",
        *models,
    ]
    if conditions:
        cmd.extend(["--conditions", *conditions])
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return cmd


def _tee_process_output(proc: subprocess.Popen[bytes], log_path: Path, prefix: str, lock: threading.Lock) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log_handle:
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, b""):
                log_handle.write(line)
                log_handle.flush()
                with lock:
                    print(prefix + line.decode("utf-8", errors="replace"), end="", flush=True)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()


def run_parallel_eval(
    gpu_specs: Sequence[dict[str, Any]],
    *,
    src_tree: Path,
    base_env: Mapping[str, str],
) -> dict[str, int]:
    """Chạy song song các tiến trình GPU và chờ tất cả kết thúc."""
    output_lock = threading.Lock()
    running: list[tuple[str, subprocess.Popen[bytes], threading.Thread]] = []
    for spec in gpu_specs:
        gpu_idx = str(spec["gpu"])
        out_dir = Path(spec["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        proc_env = build_offline_env(base_env)
        proc_env.update(
            CUDA_VISIBLE_DEVICES=gpu_idx,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PYTHONPATH=str(src_tree),
        )
        proc = subprocess.Popen(
            list(spec["command"]),
            cwd=str(src_tree),
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        reader = threading.Thread(
            target=_tee_process_output,
            args=(proc, Path(spec["log_path"]), f"[GPU {gpu_idx}] ", output_lock),
            daemon=False,
        )
        reader.start()
        running.append((gpu_idx, proc, reader))

    exit_codes: dict[str, int] = {}
    for gpu_idx, proc, reader in running:
        try:
            exit_codes[gpu_idx] = int(proc.wait())
        finally:
            reader.join()
    return exit_codes


def collect_results(
    gpu_dirs: Mapping[str, Path],
    results_dir: Path,
    split: str,
) -> list[dict[str, Any]]:
    """Gom mọi file <split>__<model_id>__<condition>.json từ từng gpu<k>/ vào results/, cấm trùng tên."""
    results_dir.mkdir(parents=True, exist_ok=True)
    pattern = f"{split}__*__*.json"
    seen_names: dict[str, str] = {}
    collected: list[dict[str, Any]] = []
    for gpu_idx in sorted(gpu_dirs, key=int):
        gpu_dir = gpu_dirs[gpu_idx]
        if not gpu_dir.is_dir():
            continue
        for file_path in sorted(gpu_dir.glob(pattern)):
            if not file_path.is_file():
                continue
            if file_path.name in seen_names:
                raise RuntimeError(
                    f"Hai GPU ghi trùng tên file kết quả '{file_path.name}': GPU {seen_names[file_path.name]} và GPU {gpu_idx}."
                )
            seen_names[file_path.name] = gpu_idx
            target = results_dir / file_path.name
            shutil.copy2(file_path, target)
            collected.append(
                {
                    "gpu": gpu_idx,
                    "filename": file_path.name,
                    "path": f"results/{file_path.name}",
                    "bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )
    return collected


def record_pip_freeze(venv_python: Path, output_path: Path, *, env: Mapping[str, str] | None = None) -> None:
    """Ghi pip_freeze.txt từ môi trường offline vào thư mục đầu ra."""
    try:
        raw = subprocess.check_output([str(venv_python), "-m", "pip", "freeze"], env=build_offline_env(env), text=True)
    except Exception:
        raw = ""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(raw, encoding="utf-8")


def build_gpu_specs(
    config: Mapping[str, Any],
    *,
    python_exe: str,
    src_tree: Path,
    permit_path: Path,
    data_root: Path,
    ckpt_root: Path,
    reference_root: Path,
    out_root: Path,
) -> list[dict[str, Any]]:
    """Dựng danh sách đặc tả tiến trình cho từng chỉ số GPU trong assignments."""
    specs: list[dict[str, Any]] = []
    for gpu_idx in sorted(config["assignments"], key=int):
        model_ids = list(config["assignments"][gpu_key := gpu_idx])
        gpu_out_dir = out_root / f"gpu{gpu_key}"
        cmd = build_eval_command(
            python_exe=python_exe,
            src_tree=src_tree,
            permit_path=permit_path,
            config_rel=config["config"],
            registry_rel=config["registry"],
            data_root=data_root,
            ckpt_root=ckpt_root,
            reference_root=reference_root,
            output_dir=gpu_out_dir,
            models=model_ids,
            conditions=config.get("conditions"),
            limit=config.get("limit"),
        )
        specs.append(
            {
                "gpu": gpu_key,
                "models": model_ids,
                "output_dir": str(gpu_out_dir),
                "log_path": str(gpu_out_dir / "run.log"),
                "command": cmd,
            }
        )
    return specs


def run_eval(
    config: Mapping[str, Any],
    *,
    input_root: Path,
    working_root: Path,
    plan_only: bool = False,
    probe_fn: Callable[[Path, Mapping[str, str]], dict[str, Any]] | None = None,
    nvidia_smi_fn: Callable[[], str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Điều phối toàn bộ pipeline chấm điểm (hoặc --plan-only)."""
    validate_eval_config(config)
    input_roots = resolve_input_roots(config, input_root)
    source_root = input_roots[config["source_dataset"]]

    src_tree = working_root / "src_tree"
    data_root = working_root / "data_root"
    ckpt_root = working_root / "ckpt_root"
    out_root = working_root / Path(*safe_relpath(config.get("output_subdir", "out"), "output_subdir").parts)
    reference_root = ckpt_root if (config["split"] == "dev" and config["reference_in_checkpoint_dataset"]) else src_tree
    permit_path = input_roots[config["permit"]["dataset"]] / Path(
        *safe_relpath(config["permit"]["file"], "permit.file").parts
    )

    if plan_only:
        verify_source_bundle(source_root, config["bundle_manifest_sha256"], config, dst_tree=None)
        verify_plan_only_inputs(config, input_roots)
        permit_obj = json.loads(permit_path.read_text(encoding="utf-8"))
        venv_py_str = str(working_root / ".xlsr-offline-env" / "bin" / "python")
        specs = build_gpu_specs(
            config,
            python_exe=venv_py_str,
            src_tree=src_tree,
            permit_path=permit_path,
            data_root=data_root,
            ckpt_root=ckpt_root,
            reference_root=reference_root,
            out_root=out_root,
        )
        plan_payload = {
            "schema_version": 1,
            "plan_only": True,
            "split": config["split"],
            "use_test": config["split"] == "test",
            "bundle_manifest_sha256": config["bundle_manifest_sha256"],
            "permit_file_sha256": sha256_file(permit_path),
            "permit_sha256": permit_obj.get("permit_sha256"),
            "input_roots": {k: str(v) for k, v in input_roots.items()},
            "working_root": str(working_root),
            "reference_root": str(reference_root),
            "commands": specs,
        }
        return 0, plan_payload

    working_root.mkdir(parents=True, exist_ok=True)
    verify_source_bundle(source_root, config["bundle_manifest_sha256"], config, dst_tree=src_tree)
    venv_python = bootstrap_offline_env(input_roots[config["offline_deps"]["dataset"]], working_root)
    runtime_info = probe_runtime_environment(
        venv_python,
        config["assignments"],
        config.get("expect_gpu_substring", "T4"),
        probe_fn=probe_fn,
        nvidia_smi_fn=nvidia_smi_fn,
    )
    stage_data_root(config, input_roots, data_root)
    stage_checkpoint_root(config["checkpoint_datasets"], input_roots, ckpt_root)

    out_root.mkdir(parents=True, exist_ok=True)
    record_pip_freeze(venv_python, out_root / "pip_freeze.txt")

    permit_obj = json.loads(permit_path.read_text(encoding="utf-8"))
    specs = build_gpu_specs(
        config,
        python_exe=str(venv_python),
        src_tree=src_tree,
        permit_path=permit_path,
        data_root=data_root,
        ckpt_root=ckpt_root,
        reference_root=reference_root,
        out_root=out_root,
    )
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    exit_codes = run_parallel_eval(specs, src_tree=src_tree, base_env=os.environ)

    gpu_dirs = {spec["gpu"]: Path(spec["output_dir"]) for spec in specs}
    collected = collect_results(gpu_dirs, out_root / "results", config["split"])
    nonzero = next((code for code in exit_codes.values() if code != 0), 0)
    report = {
        "schema_version": 1,
        "split": config["split"],
        "use_test": config["split"] == "test",
        "status": "complete" if nonzero == 0 else "failed",
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "versions": runtime_info["versions"],
        "gpu": {
            "count": runtime_info["gpu_count"],
            "names": runtime_info["gpu_names"],
            "nvidia_smi": runtime_info["nvidia_smi"],
            "expect_gpu_substring": config.get("expect_gpu_substring", "T4"),
        },
        "bundle_manifest_sha256": config["bundle_manifest_sha256"],
        "permit_file_sha256": sha256_file(permit_path),
        "permit_sha256": permit_obj.get("permit_sha256"),
        "exit_codes": exit_codes,
        "commands": specs,
        "results": collected,
    }
    atomic_json(out_root / "kaggle_eval_report.json", report)
    return (0 if nonzero == 0 else nonzero), report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Runner chấm điểm Kaggle T4 theo cấp phép (KAGGLE-EVAL-01).")
    parser.add_argument("--config", type=Path, help="File cấu hình JSON khi chạy cục bộ.")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--working-root", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--plan-only", action="store_true", help="Chỉ kiểm đầu vào và in kế hoạch lệnh, không chạy.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = build_parser().parse_args(argv)
    config = load_eval_config(args.config)
    code, payload = run_eval(
        config,
        input_root=args.input_root,
        working_root=args.working_root,
        plan_only=args.plan_only,
    )
    if args.plan_only:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"LỖI: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
