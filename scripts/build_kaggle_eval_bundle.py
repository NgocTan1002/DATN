#!/usr/bin/env python3
"""Công cụ đóng gói cục bộ cho runner chấm điểm Kaggle T4 (KAGGLE-EVAL-01); không gọi Kaggle CLI."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.kaggle import eval_runner
from scripts.build_model_registry import canonical, load_json, require, sha256_file
from scripts.evaluate_full_split import permit_digest, registry_relpath

DEFAULT_OUTPUT_ROOT = ROOT / ".kaggle" / "eval-t4"
DEFAULT_XLSR_WORKTREE = Path(r"C:\Users\Admin\Documents\DoAnTTNT-xlsr")
DEFAULT_SOURCE_ARCHIVE_PATHS: tuple[str, ...] = (
    "scripts/",
    "src/",
    "configs/",
    "reports/model_registry_v1.json",
    "reports/model_registry_x1r.json",
    "reports/model_registry_scale2.json",
)
B0_FAMILIES: frozenset[str] = frozenset({"B0-v2", "B0-v2-scale2"})
KAGGLE_REF_PATTERN = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_-]+$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
KAGGLE_T4_MACHINE_SHAPE = "NvidiaTeslaT4"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _validate_kaggle_ref(value: str, label: str) -> str:
    if not isinstance(value, str) or not KAGGLE_REF_PATTERN.fullmatch(value.strip()):
        raise ValueError(f"{label} phải có dạng đầy đủ <owner>/<slug>: {value!r}")
    return value.strip()


def _safe_bundle_name(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise ValueError(f"Tên bundle/profile không hợp lệ: {name!r}")
    return name


def _dataset_metadata(dataset_id: str, title: str, description: str) -> dict[str, Any]:
    validated_id = _validate_kaggle_ref(dataset_id, "dataset_id")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Tiêu đề dataset không được rỗng.")
    return {
        "title": title.strip(),
        "id": validated_id,
        "licenses": [{"name": "CC0-1.0"}],
        "description": description,
    }


def _collect_manifest_files(root_dir: Path, *, ignored_names: frozenset[str]) -> tuple[list[dict[str, Any]], int]:
    files: list[dict[str, Any]] = []
    total_bytes = 0
    resolved_root = root_dir.resolve()
    for path in sorted(p for p in resolved_root.rglob("*") if p.is_file()):
        rel = path.relative_to(resolved_root).as_posix()
        if rel in ignored_names:
            continue
        size = path.stat().st_size
        total_bytes += size
        files.append({"path": rel, "bytes": size, "sha256": sha256_file(path)})
    return files, total_bytes


def _extract_tar_safely(tar_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Archive chứa symlink không hợp lệ: {member.name}")
            rel = PurePosixPath(member.name.lstrip("./")) if member.name not in (".", "./") else None
            if rel is None or not rel.parts:
                continue
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Archive chứa đường dẫn không an toàn: {member.name}")
            target = (dest_resolved / Path(*rel.parts)).resolve()
            target.relative_to(dest_resolved)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Không đọc được file trong archive: {member.name}")
                with extracted, target.open("wb") as out_handle:
                    shutil.copyfileobj(extracted, out_handle)


def build_source_bundle(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    repo_root: Path = ROOT,
    commit: str = "HEAD",
    xlsr_worktree: Path = DEFAULT_XLSR_WORKTREE,
    dataset_id: str = "ngctnnguyn1111/doanttnt-eval-source",
    title: str = "DoAnTTNT Eval Source",
    include_dev_manifest: bool = False,
) -> dict[str, Any]:
    """Đóng gói cây mã nguồn sạch từ commit git + colab/xlsr_colab_entry.py từ W."""
    _validate_kaggle_ref(dataset_id, "dataset_id")
    commit_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", commit],
        capture_output=True,
        text=True,
        check=False,
    )
    if commit_proc.returncode != 0:
        raise ValueError(f"Không xác định được commit '{commit}' trong {repo_root}: {commit_proc.stderr.strip()}")
    resolved_commit = commit_proc.stdout.strip()

    archive_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "-c",
            "core.autocrlf=false",
            "archive",
            "--format=tar",
            resolved_commit,
            "--",
            *DEFAULT_SOURCE_ARCHIVE_PATHS,
        ],
        capture_output=True,
        check=False,
    )
    if archive_proc.returncode != 0:
        raise RuntimeError(f"git archive thất bại: {archive_proc.stderr.decode('utf-8', errors='replace')}")

    colab_entry_src = xlsr_worktree / "colab" / "xlsr_colab_entry.py"
    if not colab_entry_src.is_file():
        raise FileNotFoundError(f"Thiếu colab/xlsr_colab_entry.py tại worktree W: {colab_entry_src}")

    bundle_dir = output_root / "bundles" / "eval_source"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _extract_tar_safely(archive_proc.stdout, bundle_dir)

    colab_entry_dst = bundle_dir / "colab" / "xlsr_colab_entry.py"
    colab_entry_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(colab_entry_src, colab_entry_dst)
    require(sha256_file(colab_entry_src) == sha256_file(colab_entry_dst), "SHA-256 colab/xlsr_colab_entry.py nguồn và đích không khớp.")

    if include_dev_manifest:
        dev_manifest_rel = Path("data/manifests/closed_dev_full_v1.csv")
        dev_manifest_src = repo_root / dev_manifest_rel
        if not dev_manifest_src.is_file():
            raise FileNotFoundError(f"Thiếu manifest dev: {dev_manifest_src}")
        eval_cfg = load_json(bundle_dir / "configs" / "test_evaluation.json")
        expected_dev_sha = eval_cfg["dev"]["manifest_sha256"]
        actual_dev_sha = sha256_file(dev_manifest_src)
        require(
            actual_dev_sha == expected_dev_sha,
            f"SHA-256 của {dev_manifest_rel} ({actual_dev_sha}) không khớp configs/test_evaluation.json ({expected_dev_sha}).",
        )
        dev_manifest_dst = bundle_dir / dev_manifest_rel
        dev_manifest_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dev_manifest_src, dev_manifest_dst)
        require(sha256_file(dev_manifest_dst) == expected_dev_sha, "SHA-256 manifest dev sau sao chép không khớp.")

    ignored = frozenset({"eval_manifest.json", "dataset-metadata.json", "bundle_manifest.json"})
    files, total_bytes = _collect_manifest_files(bundle_dir, ignored_names=ignored)
    require(bool(files), "Bundle source không có file nào.")
    require(all("closed_test" not in item["path"].lower() for item in files), "Cấm đưa file chứa 'closed_test' vào bundle source.")

    manifest = {
        "schema_version": 1,
        "bundle_type": "source",
        "git_commit": resolved_commit,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    manifest_path = bundle_dir / "eval_manifest.json"
    _write_json(manifest_path, manifest)
    _write_json(
        bundle_dir / "dataset-metadata.json",
        _dataset_metadata(dataset_id, title, "Private verified evaluation source snapshot for DoAnTTNT."),
    )
    manifest_sha = sha256_file(manifest_path)
    return {
        "bundle_dir": str(bundle_dir),
        "dataset_id": dataset_id,
        "git_commit": resolved_commit,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "eval_manifest_sha256": manifest_sha,
    }


def build_checkpoints_bundle(
    *,
    registry_path: Path,
    models: Sequence[str],
    with_reference: bool,
    dataset_id: str,
    name: str,
    title: str | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    """Đóng gói checkpoint (và tùy chọn source_report) theo registry, giữ nguyên đường dẫn tương đối."""
    _validate_kaggle_ref(dataset_id, "dataset_id")
    safe_name = _safe_bundle_name(name)
    if not models:
        raise ValueError("Danh sách --models không được rỗng.")
    if len(set(models)) != len(models):
        raise ValueError("Danh sách --models không được chứa model_id trùng lặp.")
    if not registry_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy registry: {registry_path}")

    registry = load_json(registry_path)
    by_id = {entry["model_id"]: entry for entry in registry.get("entries", []) if isinstance(entry, dict)}

    bundle_dir = output_root / "bundles" / safe_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    copied_relpaths: set[str] = set()
    for mid in models:
        if mid not in by_id:
            raise ValueError(f"model_id không tồn tại trong registry: {mid}")
        entry = by_id[mid]
        if entry.get("family") in B0_FAMILIES:
            raise ValueError(f"Từ chối đóng gói mô hình họ B0 lên Kaggle ({entry.get('family')}): {mid}")

        ckpt_rel = registry_relpath(entry["checkpoint"])
        ckpt_src = repo_root / Path(*ckpt_rel.parts)
        if not ckpt_src.is_file():
            raise FileNotFoundError(f"Thiếu checkpoint cho {mid}: {ckpt_src}")
        require(
            sha256_file(ckpt_src) == entry["checkpoint_sha256"],
            f"SHA-256 checkpoint không khớp registry cho {mid}: {ckpt_src}",
        )
        ckpt_dst = bundle_dir / Path(*ckpt_rel.parts)
        ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_src, ckpt_dst)
        require(sha256_file(ckpt_dst) == entry["checkpoint_sha256"], f"SHA-256 checkpoint sau sao chép lệch: {mid}")
        copied_relpaths.add(ckpt_rel.as_posix())

        if with_reference:
            report_rel = registry_relpath(entry["source_report"])
            report_src = repo_root / Path(*report_rel.parts)
            if not report_src.is_file():
                raise FileNotFoundError(f"Thiếu source_report cho {mid}: {report_src}")
            require(
                sha256_file(report_src) == entry["source_report_sha256"],
                f"SHA-256 source_report không khớp registry cho {mid}: {report_src}",
            )
            report_posix = report_rel.as_posix()
            if report_posix not in copied_relpaths:
                report_dst = bundle_dir / Path(*report_rel.parts)
                report_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(report_src, report_dst)
                require(sha256_file(report_dst) == entry["source_report_sha256"], f"SHA-256 report sau sao chép lệch: {mid}")
                copied_relpaths.add(report_posix)

    files, total_bytes = _collect_manifest_files(bundle_dir, ignored_names=frozenset({"dataset-metadata.json", "bundle_manifest.json"}))
    bundle_manifest = {
        "schema_version": 1,
        "bundle_type": "checkpoints",
        "dataset_id": dataset_id,
        "registry_sha256": sha256_file(registry_path),
        "with_reference": bool(with_reference),
        "models": list(models),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    _write_json(manifest_path, bundle_manifest)
    _write_json(
        bundle_dir / "dataset-metadata.json",
        _dataset_metadata(dataset_id, title or f"DoAnTTNT Eval Checkpoints ({safe_name})", "Private XLS-R checkpoints for DoAnTTNT Kaggle evaluation."),
    )
    return {
        "bundle_dir": str(bundle_dir),
        "dataset_id": dataset_id,
        "models": list(models),
        "with_reference": bool(with_reference),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "bundle_manifest_sha256": sha256_file(manifest_path),
    }


def validate_permit_payload(permit: Mapping[str, Any]) -> None:
    """Kiểm nhẹ cấp phép tương đương evaluate_full_split.verify_permit."""
    require(permit.get("schema_version") == 1, "Cấp phép sai schema_version (phải là 1).")
    split = permit.get("split")
    require(split in ("dev", "test"), f"Cấp phép sai split: {split!r}")
    permit_sha = permit.get("permit_sha256")
    require(isinstance(permit_sha, str) and HEX64_RE.fullmatch(permit_sha) is not None, "Thiếu permit_sha256 hợp lệ.")
    require(permit_digest(dict(permit)) == permit_sha, "permit_sha256 không khớp nội dung cấp phép.")
    models = permit.get("models")
    require(isinstance(models, list) and bool(models), "Cấp phép phải chứa ít nhất một mô hình.")
    model_ids: list[str] = []
    for item in models:
        require(isinstance(item, dict), "Mục mô hình trong cấp phép không hợp lệ.")
        mid = item.get("model_id")
        require(isinstance(mid, str) and bool(mid.strip()), "Cấp phép thiếu model_id.")
        registry_relpath(item.get("checkpoint", ""))
        ckpt_sha = item.get("checkpoint_sha256")
        require(isinstance(ckpt_sha, str) and HEX64_RE.fullmatch(ckpt_sha) is not None, f"Thiếu checkpoint_sha256 cho {mid}.")
        model_ids.append(mid)
    if split == "test":
        locks = permit.get("lock_sha256")
        require(isinstance(locks, dict), "Cấp phép split == 'test' bắt buộc phải có 'lock_sha256'.")
        missing_locks = [mid for mid in model_ids if mid not in locks]
        require(not missing_locks, f"Cấp phép test thiếu lock_sha256 cho mô hình: {missing_locks}")
        for mid in model_ids:
            lock_sha = locks.get(mid)
            require(isinstance(lock_sha, str) and HEX64_RE.fullmatch(lock_sha) is not None, f"lock_sha256 không hợp lệ cho {mid}.")


def build_permit_bundle(
    *,
    permit_path: Path,
    dataset_id: str,
    name: str,
    title: str | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> dict[str, Any]:
    """Kiểm nhẹ file cấp phép và đóng gói vào bundles/<name>/."""
    _validate_kaggle_ref(dataset_id, "dataset_id")
    safe_name = _safe_bundle_name(name)
    if not permit_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấp phép: {permit_path}")
    permit = load_json(permit_path)
    require(isinstance(permit, dict), "File cấp phép phải là JSON object.")
    validate_permit_payload(permit)

    bundle_dir = output_root / "bundles" / safe_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    dst = bundle_dir / permit_path.name
    shutil.copy2(permit_path, dst)
    require(sha256_file(permit_path) == sha256_file(dst), "SHA-256 file cấp phép sau sao chép không khớp.")

    files, total_bytes = _collect_manifest_files(bundle_dir, ignored_names=frozenset({"dataset-metadata.json", "bundle_manifest.json"}))
    manifest = {
        "schema_version": 1,
        "bundle_type": "permit",
        "dataset_id": dataset_id,
        "split": permit["split"],
        "permit_sha256": permit["permit_sha256"],
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    _write_json(manifest_path, manifest)
    _write_json(
        bundle_dir / "dataset-metadata.json",
        _dataset_metadata(dataset_id, title or f"DoAnTTNT Eval Permit ({safe_name})", "Private evaluation permit for DoAnTTNT Kaggle runner."),
    )
    return {
        "bundle_dir": str(bundle_dir),
        "dataset_id": dataset_id,
        "split": permit["split"],
        "permit_sha256": permit["permit_sha256"],
        "file_count": len(files),
        "total_bytes": total_bytes,
        "bundle_manifest_sha256": sha256_file(manifest_path),
    }


def collect_kernel_dataset_sources(config: Mapping[str, Any]) -> list[str]:
    """Hợp nhất toàn bộ dataset nguồn theo thứ tự xác định và kiểm dạng <owner>/<slug>."""
    candidates: list[str] = [
        config["source_dataset"],
        config["permit"]["dataset"],
        *config["checkpoint_datasets"],
        *(item["dataset"] for item in config["data_links"]),
        config["manifest_file"]["dataset"],
        config["weights"]["dataset"],
        config["offline_deps"]["dataset"],
    ]
    sources: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        ref = _validate_kaggle_ref(raw, "dataset_sources[]")
        if ref not in seen:
            seen.add(ref)
            sources.append(ref)
    return sources


def embed_eval_config(runner_source: str, config: Mapping[str, Any]) -> str:
    """Nhúng JSON cấu hình vào giữa # EVAL_CONFIG_BEGIN và # EVAL_CONFIG_END trong eval_runner.py."""
    lines = runner_source.splitlines(keepends=True)
    begin_indices = [idx for idx, line in enumerate(lines) if line.strip() == eval_runner.CONFIG_BEGIN_MARKER]
    end_indices = [idx for idx, line in enumerate(lines) if line.strip() == eval_runner.CONFIG_END_MARKER]
    if len(begin_indices) != 1 or len(end_indices) != 1 or begin_indices[0] >= end_indices[0]:
        raise ValueError("Template eval_runner.py thiếu cặp marker # EVAL_CONFIG_BEGIN / # EVAL_CONFIG_END duy nhất.")
    dumped = json.dumps(config, ensure_ascii=False, indent=2)
    if eval_runner.CONFIG_BEGIN_MARKER in dumped or eval_runner.CONFIG_END_MARKER in dumped:
        raise ValueError("Nội dung cấu hình không được chứa chuỗi marker nhúng.")
    new_lines = [
        *lines[: begin_indices[0] + 1],
        dumped + "\n",
        *lines[end_indices[0] :],
    ]
    return "".join(new_lines)


def build_kernel_dir(
    *,
    config_path: Path,
    profile: str,
    kernel_id: str = "ngctnnguyn1111/doanttnt-eval-t4",
    title: str = "DoAnTTNT Eval T4",
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    runner_template: Path = ROOT / "deploy" / "kaggle" / "eval_runner.py",
) -> dict[str, Any]:
    """Chuẩn bị thư mục kernel (eval_runner.py đã nhúng cấu hình + kernel-metadata.json)."""
    safe_profile = _safe_bundle_name(profile)
    validated_kernel_id = _validate_kaggle_ref(kernel_id, "kernel_id")
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình kernel: {config_path}")
    config = load_json(config_path)
    require(isinstance(config, dict), "Cấu hình kernel phải là JSON object.")
    eval_runner.validate_eval_config(config)

    gpu_count = len(config["assignments"])
    if gpu_count not in (1, 2):
        raise ValueError(f"Số GPU trong assignments chỉ hỗ trợ 1 hoặc 2 trên Kaggle T4, nhận {gpu_count}.")

    dataset_sources = collect_kernel_dataset_sources(config)
    template_text = runner_template.read_text(encoding="utf-8")
    rendered_runner = embed_eval_config(template_text, config)
    compile(rendered_runner, str(runner_template), "exec")

    kernel_dir = output_root / "prepared" / safe_profile
    if kernel_dir.exists():
        shutil.rmtree(kernel_dir)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    runner_dst = kernel_dir / "eval_runner.py"
    runner_dst.write_text(rendered_runner, encoding="utf-8")
    eval_config_dst = kernel_dir / "eval_config.json"
    _write_json(eval_config_dst, config)

    metadata = {
        "id": validated_kernel_id,
        "title": title,
        "code_file": "eval_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": KAGGLE_T4_MACHINE_SHAPE,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    metadata_dst = kernel_dir / "kernel-metadata.json"
    _write_json(metadata_dst, metadata)
    return {
        "kernel_dir": str(kernel_dir),
        "profile": safe_profile,
        "kernel_id": validated_kernel_id,
        "machine_shape": KAGGLE_T4_MACHINE_SHAPE,
        "gpu_count": gpu_count,
        "dataset_sources": dataset_sources,
        "eval_runner_sha256": sha256_file(runner_dst),
        "eval_config_sha256": sha256_file(eval_config_dst),
    }


def verify_all(*, output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    """Kiểm lại toàn bộ bundle và thư mục kernel đã đóng gói dưới output_root."""
    bundles_dir = output_root / "bundles"
    prepared_dir = output_root / "prepared"
    verified_bundles: list[dict[str, Any]] = []
    verified_kernels: list[dict[str, Any]] = []

    if bundles_dir.is_dir():
        for bundle_dir in sorted(p for p in bundles_dir.iterdir() if p.is_dir()):
            meta_path = bundle_dir / "dataset-metadata.json"
            require(meta_path.is_file(), f"Thiếu dataset-metadata.json trong {bundle_dir}")
            meta = load_json(meta_path)
            _validate_kaggle_ref(meta.get("id", ""), f"{bundle_dir.name}.dataset-metadata.id")

            eval_mf = bundle_dir / "eval_manifest.json"
            bundle_mf = bundle_dir / "bundle_manifest.json"
            if eval_mf.is_file():
                mf_path = eval_mf
                ignored = frozenset({"eval_manifest.json", "dataset-metadata.json", "bundle_manifest.json"})
            elif bundle_mf.is_file():
                mf_path = bundle_mf
                ignored = frozenset({"dataset-metadata.json", "bundle_manifest.json"})
            else:
                raise ValueError(f"Thiếu manifest trong bundle: {bundle_dir}")

            manifest = load_json(mf_path)
            files = manifest.get("files")
            require(isinstance(files, list) and bool(files), f"Manifest không có danh sách files: {mf_path}")
            expected_map: dict[str, dict[str, Any]] = {}
            total_bytes = 0
            for item in files:
                rel = eval_runner.safe_relpath(item.get("path"), f"{mf_path.name}.path").as_posix()
                require(rel not in expected_map, f"Manifest lặp đường dẫn: {rel}")
                target = bundle_dir / Path(*PurePosixPath(rel).parts)
                require(target.is_file(), f"Thiếu file trong bundle {bundle_dir.name}: {rel}")
                size = target.stat().st_size
                require(size == int(item["bytes"]), f"Lệch kích thước file {rel} trong {bundle_dir.name}")
                actual_sha = sha256_file(target)
                require(actual_sha == item["sha256"], f"Lệch SHA-256 file {rel} trong {bundle_dir.name}")
                expected_map[rel] = item
                total_bytes += size

            actual_paths = {
                p.relative_to(bundle_dir).as_posix()
                for p in bundle_dir.rglob("*")
                if p.is_file() and p.relative_to(bundle_dir).as_posix() not in ignored
            }
            require(actual_paths == set(expected_map), f"Danh sách file thực tế lệch manifest trong {bundle_dir.name}")
            require(total_bytes == int(manifest["total_bytes"]), f"Lệch total_bytes trong {bundle_dir.name}")

            if manifest.get("bundle_type") == "permit":
                require(len(files) == 1, f"Bundle permit chỉ được chứa 1 file cấp phép: {bundle_dir.name}")
                permit_obj = load_json(bundle_dir / files[0]["path"])
                validate_permit_payload(permit_obj)
                require(permit_obj["permit_sha256"] == manifest["permit_sha256"], "permit_sha256 lệch bundle_manifest.json")

            verified_bundles.append(
                {
                    "name": bundle_dir.name,
                    "bundle_type": manifest.get("bundle_type"),
                    "file_count": len(files),
                    "total_bytes": total_bytes,
                    "manifest_name": mf_path.name,
                    "manifest_sha256": sha256_file(mf_path),
                }
            )

    if prepared_dir.is_dir():
        for kernel_dir in sorted(p for p in prepared_dir.iterdir() if p.is_dir()):
            runner_path = kernel_dir / "eval_runner.py"
            cfg_path = kernel_dir / "eval_config.json"
            meta_path = kernel_dir / "kernel-metadata.json"
            require(runner_path.is_file() and cfg_path.is_file() and meta_path.is_file(), f"Thiếu file trong prepared/{kernel_dir.name}")
            runner_text = runner_path.read_text(encoding="utf-8")
            compile(runner_text, str(runner_path), "exec")
            embedded = eval_runner.extract_embedded_config(runner_text)
            require(embedded is not None, f"eval_runner.py chưa được nhúng cấu hình trong {kernel_dir.name}")
            original = load_json(cfg_path)
            require(
                hashlib.sha256(canonical(embedded)).hexdigest() == hashlib.sha256(canonical(original)).hexdigest(),
                f"Cấu hình nhúng trong eval_runner.py không khớp eval_config.json tại {kernel_dir.name}",
            )
            eval_runner.validate_eval_config(embedded)
            meta = load_json(meta_path)
            require(meta.get("is_private") is True and meta.get("enable_gpu") is True and meta.get("enable_internet") is False, "kernel-metadata.json sai cờ an toàn.")
            require(meta.get("code_file") == "eval_runner.py", "code_file phải là eval_runner.py.")
            require(meta.get("machine_shape") == KAGGLE_T4_MACHINE_SHAPE, "machine_shape phải là NvidiaTeslaT4.")
            require(meta.get("dataset_sources") == collect_kernel_dataset_sources(original), "dataset_sources lệch cấu hình.")
            verified_kernels.append(
                {
                    "profile": kernel_dir.name,
                    "eval_runner_sha256": sha256_file(runner_path),
                    "eval_config_sha256": sha256_file(cfg_path),
                    "dataset_sources_count": len(meta["dataset_sources"]),
                }
            )

    require(bool(verified_bundles) or bool(verified_kernels), f"Không tìm thấy bundle hoặc kernel nào trong {output_root}.")
    return {"output_root": str(output_root), "bundles": verified_bundles, "kernels": verified_kernels}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đóng gói bundle và kernel chấm điểm Kaggle T4 (chỉ cục bộ).")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    p_src = sub.add_parser("source", help="Đóng gói source bundle từ git commit và colab/xlsr_colab_entry.py.")
    p_src.add_argument("--output-root", type=Path, default=None)
    p_src.add_argument("--commit", default="HEAD")
    p_src.add_argument("--xlsr-worktree", type=Path, default=DEFAULT_XLSR_WORKTREE)
    p_src.add_argument("--dataset-id", default="ngctnnguyn1111/doanttnt-eval-source")
    p_src.add_argument("--title", default="DoAnTTNT Eval Source")
    p_src.add_argument("--include-dev-manifest", action="store_true")
    p_src.add_argument("--repo-root", type=Path, default=ROOT)

    p_ckpt = sub.add_parser("checkpoints", help="Đóng gói checkpoint (và report tham chiếu nếu --with-reference).")
    p_ckpt.add_argument("--output-root", type=Path, default=None)
    p_ckpt.add_argument("--registry", type=Path, required=True)
    p_ckpt.add_argument("--models", nargs="+", required=True)
    p_ckpt.add_argument("--with-reference", action="store_true")
    p_ckpt.add_argument("--dataset-id", required=True)
    p_ckpt.add_argument("--name", required=True)
    p_ckpt.add_argument("--title", default=None)
    p_ckpt.add_argument("--repo-root", type=Path, default=ROOT)

    p_perm = sub.add_parser("permit", help="Kiểm và đóng gói file cấp phép.")
    p_perm.add_argument("--output-root", type=Path, default=None)
    p_perm.add_argument("--permit", type=Path, required=True)
    p_perm.add_argument("--dataset-id", required=True)
    p_perm.add_argument("--name", required=True)
    p_perm.add_argument("--title", default=None)

    p_kern = sub.add_parser("kernel", help="Chuẩn bị thư mục kernel với eval_runner.py đã nhúng cấu hình.")
    p_kern.add_argument("--output-root", type=Path, default=None)
    p_kern.add_argument("--config", type=Path, required=True)
    p_kern.add_argument("--profile", required=True)
    p_kern.add_argument("--kernel-id", default="ngctnnguyn1111/doanttnt-eval-t4")
    p_kern.add_argument("--title", default="DoAnTTNT Eval T4")
    p_kern.add_argument("--runner-template", type=Path, default=ROOT / "deploy" / "kaggle" / "eval_runner.py")

    p_ver = sub.add_parser("verify", help="Kiểm lại toàn bộ bundle và thư mục kernel đã tạo.")
    p_ver.add_argument("--output-root", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    eval_runner.configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    out_root = args.output_root or DEFAULT_OUTPUT_ROOT
    if args.command == "source":
        result = build_source_bundle(
            output_root=out_root,
            repo_root=args.repo_root,
            commit=args.commit,
            xlsr_worktree=args.xlsr_worktree,
            dataset_id=args.dataset_id,
            title=args.title,
            include_dev_manifest=args.include_dev_manifest,
        )
    elif args.command == "checkpoints":
        result = build_checkpoints_bundle(
            registry_path=args.registry,
            models=args.models,
            with_reference=args.with_reference,
            dataset_id=args.dataset_id,
            name=args.name,
            title=args.title,
            output_root=out_root,
            repo_root=args.repo_root,
        )
    elif args.command == "permit":
        result = build_permit_bundle(
            permit_path=args.permit,
            dataset_id=args.dataset_id,
            name=args.name,
            title=args.title,
            output_root=out_root,
        )
    elif args.command == "kernel":
        result = build_kernel_dir(
            config_path=args.config,
            profile=args.profile,
            kernel_id=args.kernel_id,
            title=args.title,
            output_root=out_root,
            runner_template=args.runner_template,
        )
    elif args.command == "verify":
        result = verify_all(output_root=out_root)
    else:
        raise ValueError(f"Lệnh con không hỗ trợ: {args.command}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"LỖI: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
