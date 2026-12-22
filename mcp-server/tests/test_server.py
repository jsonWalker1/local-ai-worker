import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import server as server_mod  # noqa: E402


@pytest.fixture
def repo_root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    vpn_dir = root / "vpn"
    vpn_dir.mkdir()
    (vpn_dir / "VpnReconnectManager.py").write_text(
        "class VpnReconnectManager:\n    def reconnect(self): ...\n"
    )
    (root / "unrelated.py").write_text("def totally_unrelated(): pass\n")
    return root


@pytest.fixture(autouse=True)
def reset_config_cache():
    server_mod._config_cache = None
    yield
    server_mod._config_cache = None


def _write_config(tmp_path, repo_root, log_path, worker_url="http://192.168.0.50:8787", **extra):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "repo_root": str(repo_root),
                "worker_url": worker_url,
                "log_path": str(log_path),
                **extra,
            }
        )
    )
    return cfg_path


def test_delegate_finds_files_via_keywords_and_sends_them_as_context(
    tmp_path, repo_root, monkeypatch
):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    captured = {}

    def fake_ask_worker(worker_url, prompt, context, model, timeout, request_id=None):
        captured["prompt"] = prompt
        captured["context"] = context
        return {"response": "VpnReconnectManager retries with backoff.", "model": "fake"}

    monkeypatch.setattr(server_mod, "ask_worker", fake_ask_worker)

    result = server_mod.delegate_to_coworker(
        task="Investigate why VPN reconnect sometimes gets stuck",
        task_type="investigate_bug",
    )

    assert "VpnReconnectManager retries with backoff." in result
    assert "VpnReconnectManager.py" in captured["context"]
    assert "unrelated.py" not in captured["context"]
    assert "bug investigation" in captured["prompt"]
    assert "Files examined:" in result
    assert "first-pass analysis from a smaller local model" in result


def test_delegate_defaults_to_qwen_when_model_not_specified(
    tmp_path, repo_root, monkeypatch
):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    captured = {}

    def fake_ask_worker(worker_url, prompt, context, model, timeout, request_id=None):
        captured["model"] = model
        return {"response": "ok", "model": model}

    monkeypatch.setattr(server_mod, "ask_worker", fake_ask_worker)

    server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    assert captured["model"] == "qwen2.5-coder:14b"
    assert captured["model"] == server_mod.DEFAULT_MODEL


def test_delegate_accepts_explicit_model_override(tmp_path, repo_root, monkeypatch):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    captured = {}

    def fake_ask_worker(worker_url, prompt, context, model, timeout, request_id=None):
        captured["model"] = model
        return {"response": "ok", "model": model}

    monkeypatch.setattr(server_mod, "ask_worker", fake_ask_worker)

    result = server_mod.delegate_to_coworker(
        task="investigate vpn reconnect", model="devstral:24b"
    )

    assert captured["model"] == "devstral:24b"
    assert "model=devstral:24b" in result


def test_delegate_logs_requested_model_even_on_failure(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod,
        "ask_worker",
        lambda *a, **k: (_ for _ in ()).throw(server_mod.WorkerError("down")),
    )

    server_mod.delegate_to_coworker(task="investigate vpn reconnect", model="devstral:24b")

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["model_requested"] == "devstral:24b"
    assert record["success"] is False


def test_delegate_puts_task_reminder_before_and_after_context(
    tmp_path, repo_root, monkeypatch
):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    captured = {}

    def fake_ask_worker(worker_url, prompt, context, model, timeout, request_id=None):
        captured["prompt"] = prompt
        captured["context"] = context
        return {"response": "ok"}

    monkeypatch.setattr(server_mod, "ask_worker", fake_ask_worker)

    task = "Investigate why VPN reconnect sometimes gets stuck"
    server_mod.delegate_to_coworker(task=task, task_type="investigate_bug")

    # Task must survive regardless of which end gets truncated: a short
    # reminder is prepended before the file context, and the full task
    # instructions are in `prompt`, which worker.py appends AFTER context.
    assert captured["context"].startswith(f"[Task reminder: {task}]")
    assert task in captured["prompt"]


def test_delegate_reports_selection_reason_for_each_file(tmp_path, repo_root, monkeypatch):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    assert "VpnReconnectManager.py (" in result
    assert "filename match" in result or "content density match" in result


def test_delegate_uses_scope_over_task_for_keywords_when_more_specific(
    tmp_path, repo_root, monkeypatch
):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result = server_mod.delegate_to_coworker(
        task="please look into a problem", scope="vpn reconnect"
    )
    assert "VpnReconnectManager.py" in result


def test_delegate_reports_no_matches_without_crashing(tmp_path, repo_root, monkeypatch):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result = server_mod.delegate_to_coworker(task="xyznomatchkeyword")
    assert "Files examined: none" in result
    assert "ok" in result


def test_delegate_reports_worker_errors_without_raising(tmp_path, repo_root, monkeypatch):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    def raising_ask_worker(*a, **k):
        raise server_mod.WorkerError("could not reach worker")

    monkeypatch.setattr(server_mod, "ask_worker", raising_ask_worker)

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    assert result.startswith("ERROR:")
    assert "could not reach worker" in result


def test_delegate_logs_a_jsonl_record_per_call(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker", lambda *a, **k: {"response": "ok", "model": "fake"}
    )

    server_mod.delegate_to_coworker(
        task="Investigate why VPN reconnect sometimes gets stuck",
        task_type="investigate_bug",
    )

    assert log_path.exists()
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["task_type"] == "investigate_bug"
    assert record["success"] is True
    assert "VpnReconnectManager.py" in record["files_examined"][0]
    assert "timestamp" in record


def test_delegate_logs_failed_calls_too(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod,
        "ask_worker",
        lambda *a, **k: (_ for _ in ()).throw(server_mod.WorkerError("down")),
    )

    server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["success"] is False
    assert record["error"] == "down"


def test_load_config_rejects_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        server_mod.load_config(missing)


def test_load_config_requires_repo_root_and_worker_url(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"repo_root": "/tmp/x"}))
    with pytest.raises(ValueError):
        server_mod.load_config(cfg_path)


def test_load_config_fills_new_defaults(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"repo_root": "/tmp/x", "worker_url": "http://x:1"})
    )
    config = server_mod.load_config(cfg_path)
    assert config["max_candidate_files"] == 6
    assert config["max_scan_files"] == 5000
    assert config["log_path"]


def test_load_config_derives_context_budget_from_num_ctx(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"repo_root": "/tmp/x", "worker_url": "http://x:1", "num_ctx": 8192})
    )
    config = server_mod.load_config(cfg_path)
    expected_total, expected_file = server_mod.compute_context_budget(8192)
    assert config["max_total_context_bytes"] == expected_total
    assert config["max_file_bytes"] == expected_file
    # Regression guard for the exact bug the real rerun hit: the old
    # hard-coded 60,000-byte default overflowed num_ctx=8192 by ~2x.
    assert config["max_total_context_bytes"] < 30_000


def test_load_config_respects_explicit_budget_override(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "repo_root": "/tmp/x",
                "worker_url": "http://x:1",
                "num_ctx": 8192,
                "max_total_context_bytes": 12345,
            }
        )
    )
    config = server_mod.load_config(cfg_path)
    assert config["max_total_context_bytes"] == 12345


def test_compute_context_budget_scales_with_num_ctx():
    small_total, small_file = server_mod.compute_context_budget(4096)
    large_total, large_file = server_mod.compute_context_budget(16000)
    assert large_total > small_total
    assert large_file > small_file


def test_compute_context_budget_never_goes_negative_for_tiny_num_ctx():
    total, file_budget = server_mod.compute_context_budget(100)
    assert total >= 1000
    assert file_budget >= 1000


# --- request_id -------------------------------------------------------


def test_delegate_generates_a_unique_request_id_per_call(tmp_path, repo_root, monkeypatch):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result1 = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    result2 = server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    id1 = [line for line in result1.splitlines() if line.startswith("request_id:")][0]
    id2 = [line for line in result2.splitlines() if line.startswith("request_id:")][0]
    assert id1 != id2
    # Looks like a UUID (36 chars, hyphenated) -- not asserting exact format
    # rigidly, just that it's a real generated id, not a placeholder.
    assert len(id1.split("request_id: ")[1]) == 36


def test_delegate_propagates_request_id_to_ask_worker(tmp_path, repo_root, monkeypatch):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    captured = {}

    def fake_ask_worker(worker_url, prompt, context, model, timeout, request_id=None):
        captured["request_id"] = request_id
        return {"response": "ok"}

    monkeypatch.setattr(server_mod, "ask_worker", fake_ask_worker)

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    result_id = [line for line in result.splitlines() if line.startswith("request_id:")][0].split(": ")[1]
    assert captured["request_id"] == result_id


def test_delegate_logs_the_same_request_id_it_returns(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    result_id = [line for line in result.splitlines() if line.startswith("request_id:")][0].split(": ")[1]

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["request_id"] == result_id


# --- backend identification ---------------------------------------------


def test_delegate_records_lan_backend_and_worker_host_on_success(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(
        tmp_path, repo_root, log_path, worker_url="http://192.0.2.10:8787"
    )
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    assert "backend=lan" in result
    assert "worker: 192.0.2.10" in result

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["backend"] == "lan"
    assert record["worker"] == "192.0.2.10"


# --- local fallback ------------------------------------------------------


def test_delegate_falls_back_to_local_ollama_when_lan_worker_unreachable(
    tmp_path, repo_root, monkeypatch
):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(
        tmp_path, repo_root, log_path,
        local_model="qwen3:8b", local_ollama_url="http://127.0.0.1:11434",
    )
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)

    def raising_ask_worker(*a, **k):
        raise server_mod.WorkerError("could not reach worker at http://x: connection refused")

    captured_local = {}

    def fake_ask_local_ollama(ollama_url, model, prompt, context, timeout, num_ctx=None):
        captured_local["model"] = model
        captured_local["ollama_url"] = ollama_url
        return {"response": "local answer", "model": model, "telemetry": {}}

    monkeypatch.setattr(server_mod, "ask_worker", raising_ask_worker)
    monkeypatch.setattr(server_mod, "ask_local_ollama", fake_ask_local_ollama)

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    assert "local answer" in result
    assert "backend=local" in result
    assert "worker: localhost" in result
    assert captured_local["model"] == "qwen3:8b"
    assert captured_local["ollama_url"] == "http://127.0.0.1:11434"

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2  # LAN failure record, then local success record
    lan_failure = json.loads(lines[0])
    local_success = json.loads(lines[1])
    assert lan_failure["backend"] == "lan"
    assert lan_failure["success"] is False
    assert lan_failure["error_type"] == "connection_refused"
    assert local_success["backend"] == "local"
    assert local_success["success"] is True
    assert local_success["model"] == "qwen3:8b"


def test_delegate_ignores_requested_model_for_local_fallback(tmp_path, repo_root, monkeypatch):
    # A 24B model requested for LAN must NOT be tried locally on fallback --
    # the local fallback always uses the configured local_model, regardless.
    cfg_path = _write_config(
        tmp_path, repo_root, tmp_path / "delegations.jsonl", local_model="qwen3:8b",
    )
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker",
        lambda *a, **k: (_ for _ in ()).throw(server_mod.WorkerError("down")),
    )

    captured = {}
    monkeypatch.setattr(
        server_mod, "ask_local_ollama",
        lambda ollama_url, model, prompt, context, timeout, num_ctx=None: (
            captured.__setitem__("model", model) or {"response": "ok", "telemetry": {}}
        ),
    )

    server_mod.delegate_to_coworker(task="investigate vpn reconnect", model="devstral:24b")
    assert captured["model"] == "qwen3:8b"


def test_delegate_returns_clear_error_when_lan_down_and_no_local_fallback_configured(
    tmp_path, repo_root, monkeypatch
):
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")  # no local_model
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker",
        lambda *a, **k: (_ for _ in ()).throw(server_mod.WorkerError("connection refused")),
    )

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    assert result.startswith("ERROR:")
    assert "No local fallback is configured" in result


def test_delegate_reports_both_backends_failed(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path, local_model="qwen3:8b")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker",
        lambda *a, **k: (_ for _ in ()).throw(server_mod.WorkerError("connection refused")),
    )
    monkeypatch.setattr(
        server_mod, "ask_local_ollama",
        lambda *a, **k: (_ for _ in ()).throw(server_mod.LocalOllamaError("local unreachable")),
    )

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    assert result.startswith("ERROR:")
    assert "Local fallback" in result
    assert "also failed" in result

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["backend"] == "lan"
    assert json.loads(lines[1])["backend"] == "local"
    assert json.loads(lines[1])["success"] is False


# --- telemetry parsing ---------------------------------------------------


def test_delegate_parses_successful_telemetry_into_tokens_block(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker",
        lambda *a, **k: {
            "response": "ok",
            "model": "qwen2.5-coder:14b",
            "telemetry": {
                "prompt_eval_count": 100,
                "eval_count": 50,
                "eval_duration": 500_000_000,
                "generation_tokens_per_second": 100.0,
            },
        },
    )

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    assert "Local prompt tokens: 100" in result
    assert "Local output tokens: 50" in result
    assert "Local total tokens: 150" in result
    assert "NOT measured Claude billing tokens" in result

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["tokens"]["local_prompt_tokens"] == 100
    assert record["tokens"]["local_output_tokens"] == 50
    assert record["tokens"]["local_total_tokens"] == 150
    assert record["tokens"]["tokens_saved_basis"] == "measured_local_tokens"
    assert record["telemetry"]["eval_count"] == 50


def test_delegate_handles_missing_ollama_telemetry_gracefully(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    # No "telemetry" key at all -- e.g. an old worker or an old Ollama version.
    monkeypatch.setattr(server_mod, "ask_worker", lambda *a, **k: {"response": "ok"})

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    assert "Local token telemetry unavailable" in result
    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["tokens"]["local_prompt_tokens"] is None
    assert record["tokens"]["local_total_tokens"] is None
    assert record["tokens"]["tokens_saved_basis"] == "character_estimate"


# --- no secrets/source contents in telemetry ------------------------------


def test_delegate_never_logs_context_or_response_text(tmp_path, repo_root, monkeypatch):
    log_path = tmp_path / "delegations.jsonl"
    cfg_path = _write_config(tmp_path, repo_root, log_path)
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker",
        lambda *a, **k: {"response": "SUPER SECRET RESPONSE TEXT qwerty12345", "model": "qwen2.5-coder:14b"},
    )

    server_mod.delegate_to_coworker(task="investigate vpn reconnect")

    log_contents = log_path.read_text()
    assert "SUPER SECRET RESPONSE TEXT" not in log_contents
    assert "class VpnReconnectManager" not in log_contents  # the actual file content
    assert "def reconnect" not in log_contents


# --- backward compatibility ------------------------------------------------


def test_delegate_works_with_worker_response_missing_telemetry_key(
    tmp_path, repo_root, monkeypatch
):
    # Simulates an OLD worker.py that predates telemetry support -- the
    # response shape it always had (response/model/elapsed_seconds) must
    # still work with no crash.
    cfg_path = _write_config(tmp_path, repo_root, tmp_path / "delegations.jsonl")
    monkeypatch.setattr(server_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(
        server_mod, "ask_worker",
        lambda *a, **k: {"response": "old style ok", "model": "qwen2.5-coder:14b", "elapsed_seconds": 5.0},
    )

    result = server_mod.delegate_to_coworker(task="investigate vpn reconnect")
    assert "old style ok" in result
    assert "ERROR" not in result
