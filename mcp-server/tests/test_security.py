import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from security import PathSecurityError, resolve_safe_path  # noqa: E402


@pytest.fixture
def repo_root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "main.py").write_text("print('hi')")
    return root


def test_accepts_valid_relative_path(repo_root):
    resolved = resolve_safe_path(repo_root, "src/main.py")
    assert resolved == (repo_root / "src" / "main.py").resolve()


def test_rejects_absolute_path(repo_root):
    with pytest.raises(PathSecurityError):
        resolve_safe_path(repo_root, "/etc/passwd")


def test_rejects_dotdot_traversal(repo_root):
    with pytest.raises(PathSecurityError):
        resolve_safe_path(repo_root, "../../../../etc/passwd")


def test_rejects_dotdot_traversal_mixed_with_valid_prefix(repo_root):
    with pytest.raises(PathSecurityError):
        resolve_safe_path(repo_root, "src/../../outside")


def test_rejects_empty_path(repo_root):
    with pytest.raises(PathSecurityError):
        resolve_safe_path(repo_root, "")


def test_rejects_symlink_escaping_root(repo_root, tmp_path):
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("top secret")
    symlink = repo_root / "escape_link"
    symlink.symlink_to(outside_secret)

    with pytest.raises(PathSecurityError):
        resolve_safe_path(repo_root, "escape_link")


def test_allows_symlink_staying_inside_root(repo_root):
    symlink = repo_root / "alias.py"
    symlink.symlink_to(repo_root / "src" / "main.py")

    resolved = resolve_safe_path(repo_root, "alias.py")
    assert resolved == (repo_root / "src" / "main.py").resolve()
