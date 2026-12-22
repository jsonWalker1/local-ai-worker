"""Builds a text context blob from repository files for the local AI worker.

Intentionally simple: the caller tells us which files or
directories are relevant, we read them read-only, and concatenate them with
size limits. Finding the files is repo_search.py's job.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from security import PathSecurityError, resolve_safe_path

# Directories we never want to walk into, even if explicitly requested,
# because they are large, generated, or binary-heavy and not useful context.
SKIP_DIR_NAMES = {
    ".git",
    "node_modules",
    "build",
    ".gradle",
    ".idea",
    "DerivedData",
    "Pods",
    ".build",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".next",
    ".cache",
    "coverage",
}

# Extensions we treat as binary/non-useful and skip when walking directories.
SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".jar", ".apk",
    ".so", ".dylib", ".dll", ".class", ".o", ".a", ".exe", ".woff", ".woff2",
    ".ttf", ".mp4", ".mov", ".sqlite", ".db",
}

# Files that usually hold secrets. They are never sent to the worker, not even
# when the caller asks for them by name.
SENSITIVE_NAMES = {
    ".netrc", ".npmrc", ".pypirc", ".pgpass", ".htpasswd", "credentials",
    "credentials.json", "secrets.json", "secrets.yml", "secrets.yaml",
    "id_rsa", "id_ecdsa", "id_ed25519", "terraform.tfstate",
}
SENSITIVE_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".tfvars", ".tfstate"}
ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}


def is_sensitive_file(path: Path) -> bool:
    name = path.name.lower()
    if name in ENV_TEMPLATES:
        return False
    return (
        name == ".env"
        or name.startswith(".env.")
        or name in SENSITIVE_NAMES
        or path.suffix.lower() in SENSITIVE_EXTENSIONS
    )


@dataclass
class ContextResult:
    text: str
    warnings: list[str] = field(default_factory=list)
    files_included: list[str] = field(default_factory=list)


def _iter_candidate_files(full_path: Path, relative_label: str):
    if full_path.is_file():
        yield full_path, relative_label
        return
    if not full_path.is_dir():
        return
    for child in sorted(full_path.rglob("*")):
        if any(part in SKIP_DIR_NAMES for part in child.parts):
            continue
        if child.is_file() and child.suffix.lower() not in SKIP_EXTENSIONS:
            yield child, str(child.relative_to(full_path.parent))


def build_context(
    repo_root: Path,
    paths: list[str],
    max_file_bytes: int = 200_000,
    max_total_bytes: int = 400_000,
) -> ContextResult:
    warnings: list[str] = []
    files_included: list[str] = []
    chunks: list[str] = []
    total_bytes = 0

    for rel_path in paths:
        try:
            full_path = resolve_safe_path(repo_root, rel_path)
        except PathSecurityError as e:
            warnings.append(f"skipped {rel_path!r}: {e}")
            continue

        if not full_path.exists():
            warnings.append(f"skipped {rel_path!r}: does not exist")
            continue

        for file_path, label in _iter_candidate_files(full_path, rel_path):
            if total_bytes >= max_total_bytes:
                warnings.append(
                    f"context truncated at max_total_bytes={max_total_bytes}; "
                    f"remaining files (including {label}) were not included"
                )
                break

            # Check the resolved name too, so a symlink cannot hide a secret.
            if is_sensitive_file(file_path) or is_sensitive_file(file_path.resolve()):
                warnings.append(f"skipped {label!r}: may contain secrets")
                continue

            try:
                data = file_path.read_bytes()
            except OSError as e:
                warnings.append(f"skipped {label!r}: read error ({e})")
                continue

            if b"\x00" in data[:1024]:
                warnings.append(f"skipped {label!r}: looks binary")
                continue

            if len(data) > max_file_bytes:
                data = data[:max_file_bytes]
                warnings.append(
                    f"truncated {label!r} to max_file_bytes={max_file_bytes}"
                )

            remaining = max_total_bytes - total_bytes
            if len(data) > remaining:
                data = data[:remaining]
                warnings.append(f"truncated {label!r} to fit max_total_bytes")

            text = data.decode("utf-8", errors="replace")
            chunks.append(f"--- file: {label} ---\n{text}")
            files_included.append(label)
            total_bytes += len(data)

    return ContextResult(text="\n\n".join(chunks), warnings=warnings, files_included=files_included)
