"""Atomic Hugging Face Bucket downloader and safe ZIP extractor for RELLIS-3D."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

from tqdm import tqdm

from rellis3d_devkit.calibration import DEFAULT_CALIBRATION_FILE, DEPTH_RELEASE_CALIBRATION_FILES
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.registry import REGISTRY_DIR, get_package, get_sequence

EXTRACT_COMPLETE_MARKER = ".rellis3d_extract_complete"
DEFAULT_HTTP_TIMEOUT_S = 60.0
MAX_ZIP_MEMBERS = 250_000
MAX_ZIP_TOTAL_BYTES = 120 * 1024**3
MAX_ZIP_MEMBER_BYTES = 70 * 1024**3
# Real sparse uint32 SemanticKITTI .label members legitimately reach 206.3x while the full
# archive aggregate ratio is ~39x; pure zero-filled DEFLATE bombs hit ~1000x.
MAX_ZIP_MEMBER_RATIO = 300.0
MAX_ZIP_AGGREGATE_RATIO = 120.0
MAX_ZIP_RATIO = MAX_ZIP_MEMBER_RATIO


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_head_bytes(path: Path, n: int = 512) -> bytes:
    try:
        with path.open("rb") as fh:
            return fh.read(n)
    except OSError:
        return b""


def _validate_file_magic(path: Path, *, logical_name: str | None = None) -> None:
    """Validate file magic against the logical destination filename (never a `.part` temp suffix)."""
    name_l = (logical_name or path.name).lower()
    head = _read_head_bytes(path, 512)
    low = head.lstrip().lower()
    if not name_l.endswith((".html", ".htm")) and low.startswith((b"<!doctype html", b"<html")):
        raise ValueError(f"File '{logical_name or path}' appears to be an HTML error page.")
    if name_l.endswith(".zip") and not head.startswith(b"PK"):
        raise ValueError(f"File '{logical_name or path}' is not a valid ZIP archive (bad magic header).")
    if name_l.endswith(".bag") and not head.startswith(b"#ROSBAG V2.0\n"):
        raise ValueError(f"File '{logical_name or path}' is not a valid ROS 1 V2.0 bag (bad magic header).")


def download_url(
    url: str,
    dest: Path,
    *,
    overwrite: bool = False,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    max_bytes: int | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> Path:
    """Download a file via HTTPS with atomic staging, redirect-HTTPS enforcement, and byte caps."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        _validate_file_magic(dest, logical_name=dest.name)
        if expected_size is not None and dest.stat().st_size != expected_size:
            raise ValueError(
                f"Existing file {dest} has size {dest.stat().st_size}, expected {expected_size}. "
                "Re-run with overwrite=True."
            )
        if expected_sha256 is not None and _sha256_file(dest) != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch on existing file {dest}. Re-run with overwrite=True.")
        return dest

    byte_cap = expected_size if expected_size is not None else max_bytes
    require_https = url.lower().startswith("https://")

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rellis3d-devkit/0.1"})
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            final_url = resp.geturl()
            if require_https and not final_url.lower().startswith("https://"):
                raise RuntimeError(f"Insecure redirect from HTTPS to {final_url!r}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype and dest.suffix.lower() not in (".html", ".htm"):
                raise RuntimeError(f"Unexpected HTML response ({ctype}) for {url}")
            clen = resp.headers.get("Content-Length")
            total = int(clen) if clen and clen.isdigit() else None
            if total is not None and expected_size is not None and total != expected_size:
                raise RuntimeError(
                    f"Declared Content-Length {total} != expected_size {expected_size} for {dest.name}"
                )
            if total is not None and byte_cap is not None and total > byte_cap:
                raise RuntimeError(f"Declared Content-Length {total} exceeds byte cap {byte_cap}.")

            n_read = 0
            with tmp.open("wb") as fh, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    n_read += len(chunk)
                    if byte_cap is not None and n_read > byte_cap:
                        raise RuntimeError(
                            f"Download for {dest.name} exceeded byte cap ({n_read} > {byte_cap}); aborted."
                        )
                    fh.write(chunk)
                    pbar.update(len(chunk))
            if total is not None and n_read != total:
                raise RuntimeError(f"Truncated download for {dest.name}: {n_read} != {total}")

        _validate_file_magic(tmp, logical_name=dest.name)
        if expected_size is not None and tmp.stat().st_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {dest.name}: got {tmp.stat().st_size}, expected {expected_size}"
            )
        if expected_sha256 is not None and _sha256_file(tmp) != expected_sha256.lower():
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}")
        os.replace(tmp, dest)
        return dest
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def extract_zip(
    zip_path: Path,
    target_dir: Path,
    *,
    overwrite: bool = False,
    marker_name: str | None = None,
    max_members: int = MAX_ZIP_MEMBERS,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
    max_member_bytes: int = MAX_ZIP_MEMBER_BYTES,
    max_compression_ratio: float = MAX_ZIP_MEMBER_RATIO,
    max_aggregate_ratio: float = MAX_ZIP_AGGREGATE_RATIO,
) -> Path:
    """Transactionally extract a ZIP into ``target_dir`` with zip-slip, sharded ZIP-bomb, and digest checks."""
    zip_p = Path(zip_path)
    zip_sha = _sha256_file(zip_p)
    marker = target_dir / (marker_name or f"{EXTRACT_COMPLETE_MARKER}.{zip_p.stem}.json")
    if target_dir.exists() and marker.is_file() and not overwrite:
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
            if meta.get("zip_sha256") == zip_sha and all(
                (target_dir / rel).exists() for rel in meta.get("sample_members", [])
            ):
                return target_dir
        except (OSError, json.JSONDecodeError):
            pass

    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()

    with tempfile.TemporaryDirectory(dir=target_dir, prefix=f".stage_{zip_p.stem}_") as stage:
        stage_root = Path(stage)
        stage_resolved = stage_root.resolve()
        extracted_rel_files: list[str] = []

        with zipfile.ZipFile(zip_p, "r") as zf:
            infos = zf.infolist()
            if len(infos) > int(max_members):
                raise RuntimeError(f"Zip '{zip_p}' has {len(infos)} members (limit={max_members}).")

            total_declared_uncomp = 0
            total_declared_comp = 0
            seen_dests: set[Path] = set()
            for info in infos:
                # Reject absolute or escaping paths
                if info.filename.startswith(("/", "\\")):
                    raise RuntimeError(f"Unsafe zip member path '{info.filename}' in {zip_p}")
                out_member = (stage_root / info.filename).resolve()
                if stage_resolved not in out_member.parents and out_member != stage_resolved:
                    raise RuntimeError(f"Unsafe zip member path '{info.filename}' in {zip_p}")
                if not info.is_dir():
                    if out_member in seen_dests:
                        raise RuntimeError(f"Duplicate normalized zip member path '{info.filename}' in {zip_p}")
                    seen_dests.add(out_member)
                # Reject symlinks inside zip (Unix mode 0o120000)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise RuntimeError(f"Symlink zip member '{info.filename}' is not permitted in {zip_p}")

                if info.file_size > int(max_member_bytes):
                    raise RuntimeError(f"Zip member '{info.filename}' exceeds size limit.")
                if info.file_size > 0:
                    if info.compress_size <= 0:
                        raise RuntimeError(
                            f"Suspicious zero compressed size for non-empty member '{info.filename}' in {zip_p}."
                        )
                    ratio = info.file_size / float(info.compress_size)
                    if ratio > float(max_compression_ratio):
                        raise RuntimeError(
                            f"Suspicious compression ratio ({ratio:.1f}x) for '{info.filename}' in {zip_p}."
                        )
                total_declared_uncomp += info.file_size
                total_declared_comp += info.compress_size
                if total_declared_uncomp > int(max_total_bytes):
                    raise RuntimeError(f"Total uncompressed size of '{zip_p}' exceeds limit.")

            if total_declared_uncomp > 0 and total_declared_comp > 0:
                agg_ratio = total_declared_uncomp / float(total_declared_comp)
                if agg_ratio > float(max_aggregate_ratio):
                    raise RuntimeError(
                        f"Aggregate compression ratio ({agg_ratio:.1f}x) exceeds limit {max_aggregate_ratio}x."
                    )
            free_bytes = shutil.disk_usage(target_dir).free
            if total_declared_uncomp > free_bytes:
                raise RuntimeError(
                    f"Insufficient free disk space to extract '{zip_p}': need {total_declared_uncomp:,} B, "
                    f"available {free_bytes:,} B."
                )

            # Meter actual extracted bytes while writing to staging
            actual_total = 0
            for info in infos:
                if info.is_dir():
                    (stage_root / info.filename).mkdir(parents=True, exist_ok=True)
                    continue
                dst_stage = stage_root / info.filename
                dst_stage.parent.mkdir(parents=True, exist_ok=True)
                # Verify collision policy before publishing
                dst_final = (target_dir / info.filename).resolve()
                if target_resolved not in dst_final.parents and dst_final != target_resolved:
                    raise RuntimeError(f"Unsafe zip member path '{info.filename}' in {zip_p}")
                if dst_final.exists() and not overwrite:
                    raise FileExistsError(
                        f"Target file already exists: {dst_final} (pass overwrite=True to replace)."
                    )
                member_bytes = 0
                with zf.open(info, "r") as src_f, dst_stage.open("wb") as out_f:
                    while True:
                        buf = src_f.read(1024 * 1024)
                        if not buf:
                            break
                        member_bytes += len(buf)
                        actual_total += len(buf)
                        if member_bytes > int(max_member_bytes) or actual_total > int(max_total_bytes):
                            raise RuntimeError(f"Actual decompressed bytes in '{zip_p}' exceeded safety limit.")
                        out_f.write(buf)
                extracted_rel_files.append(info.filename)

        # Publish staged files into target_dir atomically per file
        for rel in extracted_rel_files:
            src_f = stage_root / rel
            dst_f = target_dir / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src_f, dst_f)

    marker_payload = {
        "source": zip_p.name,
        "zip_sha256": zip_sha,
        "num_files": len(extracted_rel_files),
        "sample_members": extracted_rel_files[:10],
    }
    marker.write_text(json.dumps(marker_payload, indent=2) + "\n", encoding="utf-8")
    return target_dir


def sync_bundled_calibrations(paths: DataPaths, *, overwrite: bool = False) -> list[Path]:
    """Ensure `<root>/calibration/` matches the bundled calibration files & ontology by SHA-256."""
    paths.calibration_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    calib_files = sorted({DEFAULT_CALIBRATION_FILE, *DEPTH_RELEASE_CALIBRATION_FILES.values()})
    for fname in (*calib_files, "ontology.yaml"):
        src = REGISTRY_DIR / fname
        dst = paths.calibration_dir / fname
        if overwrite or not dst.exists() or _sha256_file(dst) != _sha256_file(src):
            shutil.copy2(src, dst)
            written.append(dst)
    return written


def download_packages(
    keys: Iterable[str],
    *,
    root: str | Path | None = None,
    extract: bool = True,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download (and optionally extract) one or more official RELLIS-3D packages."""
    paths = DataPaths.resolve(root)
    sync_bundled_calibrations(paths, overwrite=overwrite)
    results: dict[str, Path] = {}
    for key in keys:
        pkg = get_package(key)
        zip_dest = paths.downloads_dir / pkg.filename
        download_url(
            pkg.url,
            zip_dest,
            overwrite=overwrite,
            expected_size=pkg.size_bytes,
        )
        if extract and zip_dest.suffix == ".zip":
            extract_target = paths.calibration_dir if pkg.modality == "calibration" else paths.root
            extract_zip(zip_dest, extract_target, overwrite=overwrite)
            results[key] = extract_target
        else:
            results[key] = zip_dest
    return results


def download_bags(
    sequences: Iterable[str],
    *,
    root: str | Path | None = None,
    bag_kind: str = "merged",
    extract: bool = True,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download merged or synced ROS 1 bags for one or more sequences (`00000`..`00004`)."""
    if bag_kind not in ("merged", "synced"):
        raise ValueError("bag_kind must be 'merged' or 'synced'.")
    paths = DataPaths.resolve(root)
    sync_bundled_calibrations(paths, overwrite=overwrite)
    out: dict[str, Path] = {}
    for s in sequences:
        meta = get_sequence(s)
        url = meta.merged_bag_url if bag_kind == "merged" else meta.synced_bag_url
        exp_sz = meta.merged_bag_size_bytes if bag_kind == "merged" else meta.synced_bag_size_bytes
        fname = Path(url).name
        zip_dest = paths.downloads_dir / fname
        download_url(url, zip_dest, overwrite=overwrite, expected_size=exp_sz)
        if extract:
            seq_bag_dir = paths.bags_dir / meta.name
            extract_zip(zip_dest, seq_bag_dir, overwrite=overwrite)
            out[meta.name] = seq_bag_dir
        else:
            out[meta.name] = zip_dest
    return out


TASK_PRESETS: dict[str, list[str]] = {
    "example": ["ontology", "calib_bundle", "image_examples", "lidar_example"],
    "calibrations": ["ontology", "calib_bundle"],
    "rgb-seg": ["ontology", "calib_bundle", "images_full", "image_labels_id", "image_split"],
    "rgbd-seg": [
        "ontology",
        "calib_bundle",
        "images_full",
        "image_labels_id",
        "image_split",
        "depth_basler_rgbd",
    ],
    "lidar-seg": ["ontology", "calib_bundle", "os1_bin", "os1_labels", "lidar_poses", "lidar_split"],
    "vel-seg": ["ontology", "calib_bundle", "vel_bin", "vel_labels", "lidar_poses", "lidar_split"],
    # The rectified stereo archive is still the 2026-12-22 one and carries that release's metadata file,
    # so it is unpacked before the depth archives.
    "stereo-depth": [
        "calib_bundle",
        "nerian_rectified_stereo",
        "depth_stereo_pure",
        "depth_fused_os1_stereo",
        "depth_basler_rgbd",
    ],
    "odometry": ["calib_bundle", "os1_bin", "lidar_poses"],
}


def download_task(
    task: str,
    *,
    root: str | Path | None = None,
    extract: bool = True,
    overwrite: bool = False,
) -> dict[str, object]:
    """Download all required assets for a named RELLIS-3D benchmark task preset."""
    if task not in TASK_PRESETS:
        raise ValueError(f"Unknown task preset '{task}'. Available: {sorted(TASK_PRESETS)}")
    paths = DataPaths.resolve(root)
    downloaded = download_packages(
        TASK_PRESETS[task], root=paths.root, extract=extract, overwrite=overwrite
    )
    return {
        "root": str(paths.root),
        "task": task,
        "packages": {k: str(v) for k, v in downloaded.items()},
    }
