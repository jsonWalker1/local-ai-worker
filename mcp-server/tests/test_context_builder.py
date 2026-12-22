import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from context_builder import build_context  # noqa: E402


@pytest.fixture
def repo_root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("print('a')")
    (root / "b.py").write_text("print('b')")
    pkg = root / "pkg"
    pkg.mkdir()
    (pkg / "c.py").write_text("print('c')")
    (pkg / "image.png").write_bytes(b"\x89PNG\x00fakebinarydata")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("should never be read")
    return root


def test_includes_single_file(repo_root):
    result = build_context(repo_root, ["a.py"])
    assert "print('a')" in result.text
    assert "a.py" in result.files_included


def test_walks_directory_and_skips_binary_and_git(repo_root):
    result = build_context(repo_root, ["pkg", ".git"])
    assert any("c.py" in f for f in result.files_included)
    assert not any("image.png" in f for f in result.files_included)
    assert not any("config" in f and ".git" in f for f in result.files_included)


def test_reports_missing_path_as_warning(repo_root):
    result = build_context(repo_root, ["does_not_exist.py"])
    assert result.text == ""
    assert any("does not exist" in w for w in result.warnings)


def test_rejects_path_traversal_as_warning_not_exception(repo_root):
    result = build_context(repo_root, ["../outside.py"])
    assert result.text == ""
    assert any("escapes repo_root" in w for w in result.warnings)


def test_truncates_oversized_single_file(repo_root):
    big = repo_root / "big.py"
    big.write_text("x" * 1000)
    result = build_context(repo_root, ["big.py"], max_file_bytes=100)
    assert any("truncated" in w for w in result.warnings)
    included_chunk = [c for c in result.text.split("--- file:") if "big.py" in c][0]
    assert included_chunk.count("x") <= 100


def test_stops_once_total_budget_exhausted(repo_root):
    result = build_context(repo_root, ["a.py", "b.py"], max_total_bytes=5)
    assert len(result.files_included) <= 1
    assert any("truncated" in w for w in result.warnings)
