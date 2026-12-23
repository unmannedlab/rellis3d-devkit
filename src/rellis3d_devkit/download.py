"""Atomic Hugging Face Bucket downloader and safe ZIP extractor for RELLIS-3D."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

from tqdm import tqdm

from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.registry import REGISTRY_DIR, get_package, get_sequence

EXTRACT_COMPLETE_MARKER = ".rellis3d_extract_complete"
DEFAULT_HTTP_TIMEOUT_S = 60.0
MAX_ZIP_MEMBERS = 250_000
MAX_ZIP_TOTAL_BYTES = 80 * 1024**3
MAX_ZIP_MEMBER_BYTES = 70 * 1024**3
MAX_ZIP_RATIO = 120.0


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


def _validate_file_magic(path: Path) -> None:
    head = _read_head_bytes(path, 512)
    low = head.lstrip().lower()
    if path.suffix.lower() not in (".html", ".htm") and low.startswith(
        (b"<!doctype html", b"<html")
    ):
        raise ValueError(f"File '{path}' appears to be an HTML error page.")
    name_l = path.name.lower()
    if name_l.endswith(".zip") and not head.startswith(b"PK"):
        raise ValueError(f"File '{path}' is not a valid ZIP archive (bad magic header).")
    if name_l.endswith(".bag") and not head.startswith(b"#ROSBAG V2.0\n"):
        raise ValueError(f"File '{path}' is not a valid ROS 1 V2.0 bag (bad magic header).")


def download_url(
    url: str,
    dest: Path,
    *,
    overwrite: bool = False,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> Path:
    """Download a file via HTTPS with atomic temp staging and integrity checks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        _validate_file_magic(dest)
        if expected_size is not None and dest.stat().st_size != expected_size:
            raise ValueError(
                f"Existing file {dest} has size {dest.stat().st_size}, expected {expected_size}. "
                "Re-run with overwrite=True."
            )
        if expected_sha256 is not None and _sha256_file(dest) != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch on existing file {dest}. Re-run with overwrite=True.")
        return dest

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rellis3d-devkit/0.1"})
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype and dest.suffix.lower() not in (".html", ".htm"):
                raise RuntimeError(f"Unexpected HTML response ({ctype}) for {url}")
            clen = resp.headers.get("Content-Length")
            total = int(clen) if clen and clen.isdigit() else None
            n_read = 0
            with tmp.open("wb") as fh, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    n_read += len(chunk)
                    pbar.update(len(chunk))
            if total is not None and n_read != total:
                raise RuntimeError(f"Truncated download for {dest.name}: {n_read} != {total}")

        _validate_file_magic(tmp)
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
    max_compression_ratio: float = MAX_ZIP_RATIO,
) -> Path:
    """Safely extract a ZIP into ``target_dir`` with zip-slip, ZIP-bomb, and CRC checks."""
    marker = target_dir / (marker_name or f"{EXTRACT_COMPLETE_MARKER}.{zip_path.stem}")
    if target_dir.exists() and marker.is_file() and not overwrite:
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > int(max_members):
            raise RuntimeError(f"Zip '{zip_path}' has {len(infos)} members (limit={max_members}).")
        total_uncompressed = 0
        for info in infos:
            out_member = (target_dir / info.filename).resolve()
            if target_resolved not in out_member.parents and out_member != target_resolved:
                raise RuntimeError(f"Unsafe zip member path '{info.filename}' in {zip_path}")
            if info.file_size > int(max_member_bytes):
                raise RuntimeError(f"Zip member '{info.filename}' exceeds size limit.")
            if info.file_size > 1_048_576 and info.compress_size > 0:
                ratio = info.file_size / float(info.compress_size)
                if ratio > float(max_compression_ratio):
                    raise RuntimeError(f"Suspicious compression ratio ({ratio:.1f}x) in {zip_path}")
            total_uncompressed += info.file_size
            if total_uncompressed > int(max_total_bytes):
                raise RuntimeError(f"Total uncompressed size of '{zip_path}' exceeds limit.")
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted zip member '{bad}' in {zip_path}")
        zf.extractall(target_dir)

    marker.write_text(f"source={zip_path.name}\n", encoding="utf-8")
    return target_dir


def sync_bundled_calibrations(paths: DataPaths, *, overwrite: bool = False) -> list[Path]:
    """Copy bundled 2026-12-22 calibration and ontology YAMLs into `<root>/calibration/`."""
    paths.calibration_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fname in ("calib_20261222.yaml", "ontology.yaml"):
        dst = paths.calibration_dir / fname
        if overwrite or not dst.exists():
            shutil.copy2(REGISTRY_DIR / fname, dst)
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
        fname = Path(url).name
        zip_dest = paths.downloads_dir / fname
        download_url(url, zip_dest, overwrite=overwrite)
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
