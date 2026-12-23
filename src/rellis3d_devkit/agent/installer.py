"""Install bundled RELLIS-3D AI agent skills, rules, and Antigravity plugin."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path


def _locate_agent_assets() -> tuple[Path, Path]:
    pkg_dir = Path(__file__).resolve().parent.parent
    wheel_assets = pkg_dir / "agent_assets"
    if (wheel_assets / ".agents").is_dir():
        return wheel_assets / ".agents", wheel_assets / "AGENTS.md"
    repo_root = pkg_dir.parent.parent
    if (repo_root / ".agents").is_dir():
        return repo_root / ".agents", repo_root / "AGENTS.md"
    raise FileNotFoundError(f"Bundled agent assets not found at {wheel_assets} or {repo_root}.")


def _paths_overlap(src: Path, dst: Path) -> bool:
    s, d = src.resolve(), dst.resolve()
    return s == d or s in d.parents or d in s.parents


def _safe_copy_tree(src: Path, dst: Path, *, overwrite: bool) -> Path:
    if _paths_overlap(src, dst):
        return dst
    if dst.exists() and not overwrite:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".rellis3d_stage_") as stage:
        staged = Path(stage) / dst.name
        shutil.copytree(src, staged)
        backup: Path | None = None
        if dst.exists():
            backup = Path(stage) / f"{dst.name}.bak"
            dst.rename(backup)
        try:
            staged.rename(dst)
        except Exception:
            if backup is not None and backup.exists() and not dst.exists():
                backup.rename(dst)
            raise
    return dst


def install_agent_skills(
    target: str = "workspace",
    *,
    dest_root: str | Path | None = None,
    include_plugin: bool = True,
    include_agents_md: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    """Install RELLIS-3D skills/plugin into workspace (.agents), global (~/.gemini/config), claude, or codex."""
    src_agents, src_agents_md = _locate_agent_assets()
    base = Path(dest_root).expanduser().resolve() if dest_root else Path.cwd().resolve()

    t = target.lower()
    if t == "workspace":
        cfg_root = base / ".agents"
    elif t == "global":
        cfg_root = Path.home() / ".gemini" / "config"
    elif t == "claude":
        cfg_root = base / ".claude"
    elif t == "codex":
        cfg_root = base / ".codex"
    else:
        raise ValueError(f"Unsupported target '{target}'. Expected workspace, global, claude, or codex.")

    installed: list[Path] = []
    dst_skills = cfg_root / "skills"
    dst_skills.mkdir(parents=True, exist_ok=True)
    for skill_dir in sorted((src_agents / "skills").iterdir()):
        if skill_dir.is_dir():
            installed.append(_safe_copy_tree(skill_dir, dst_skills / skill_dir.name, overwrite=overwrite))

    if include_plugin and t in ("workspace", "global"):
        src_plugin = src_agents / "plugins" / "rellis3d-devkit"
        if src_plugin.is_dir():
            installed.append(
                _safe_copy_tree(src_plugin, cfg_root / "plugins" / "rellis3d-devkit", overwrite=overwrite)
            )

    if include_agents_md and src_agents_md.is_file():
        dst_md = base / "AGENTS.md"
        if not _paths_overlap(src_agents_md, dst_md) and (not dst_md.exists() or overwrite):
            shutil.copy2(src_agents_md, dst_md)
        installed.append(dst_md)

    return installed
