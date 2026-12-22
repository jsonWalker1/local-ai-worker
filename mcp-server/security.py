"""Path validation for read-only repository access.

The only filesystem access the MCP server performs is reading files inside
a configured repo_root, for paths explicitly requested by the caller. This
module is the single choke point for that: every path must pass through
resolve_safe_path before it is opened.
"""
from __future__ import annotations

from pathlib import Path


class PathSecurityError(ValueError):
    pass


def resolve_safe_path(repo_root: Path, relative_path: str) -> Path:
    """Resolve `relative_path` against `repo_root` and ensure the result
    stays inside repo_root, following symlinks.

    Rejects:
      - absolute paths
      - '..' traversal that escapes repo_root
      - symlinks that resolve outside repo_root
    """
    if not relative_path or relative_path.strip() == "":
        raise PathSecurityError("empty path")

    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise PathSecurityError(f"absolute paths are not allowed: {relative_path}")

    root_resolved = repo_root.resolve()
    full_path = (root_resolved / candidate).resolve()

    try:
        full_path.relative_to(root_resolved)
    except ValueError:
        raise PathSecurityError(
            f"path escapes repo_root: {relative_path!r} -> {full_path}"
        )

    return full_path
