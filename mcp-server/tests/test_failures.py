"""Failures that used to escape as raw exceptions, and files that must not leave the Mac."""
import http.client
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import context_builder  # noqa: E402
import local_ollama  # noqa: E402
import repo_search  # noqa: E402
import server as server_mod  # noqa: E402
import worker_client  # noqa: E402

DROPS = [TimeoutError("timed out"), http.client.RemoteDisconnected("closed connection")]


@pytest.mark.parametrize("exc", DROPS)
def test_worker_client_wraps_drops_while_waiting(exc):
    with mock.patch.object(worker_client.urllib.request, "urlopen", side_effect=exc):
        with pytest.raises(worker_client.WorkerError) as caught:
            worker_client.ask_worker("http://127.0.0.1:1", "p", "", None, 1)
    expected = "timeout" if isinstance(exc, TimeoutError) else "connection_reset"
    assert server_mod.classify_error(caught.value) == expected


@pytest.mark.parametrize("exc", DROPS)
def test_local_ollama_wraps_drops_while_waiting(exc):
    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=exc):
        with pytest.raises(local_ollama.LocalOllamaError):
            local_ollama.ask_local_ollama("http://127.0.0.1:1", "m", "p", "", 1)


@pytest.mark.parametrize("name", [".env", ".env.local", "server.key", "id_ed25519", "prod.tfvars"])
def test_secret_files_are_neither_found_nor_sent(tmp_path, name):
    (tmp_path / name).write_text("database password = hunter2")
    (tmp_path / "database.py").write_text("def database_password(): ...")

    found = repo_search.find_candidate_files(tmp_path, ["database", "password"])
    assert found.paths == ["database.py"]

    asked = context_builder.build_context(tmp_path, [name])
    assert "hunter2" not in asked.text
    assert any("may contain secrets" in w for w in asked.warnings)


def test_symlink_cannot_hide_a_secret(tmp_path):
    (tmp_path / ".env").write_text("hunter2")
    (tmp_path / "notes.txt").symlink_to(tmp_path / ".env")
    assert "hunter2" not in context_builder.build_context(tmp_path, ["notes.txt"]).text


def test_env_example_is_still_readable(tmp_path):
    (tmp_path / ".env.example").write_text("DB_HOST=")
    assert "DB_HOST" in context_builder.build_context(tmp_path, [".env.example"]).text
