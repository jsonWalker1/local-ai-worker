import json
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import local_ollama  # noqa: E402


def _fake_response(payload: dict):
    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(payload).encode("utf-8")

    return FakeResp()


def test_ask_local_ollama_combines_context_and_prompt_like_worker_does():
    captured = {}

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data)
        return _fake_response({"response": "ok"})

    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=fake_urlopen):
        result = local_ollama.ask_local_ollama(
            "http://127.0.0.1:11434", model="qwen3:8b",
            prompt="the task", context="the context", timeout=30,
        )

    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["body"]["prompt"] == "the context\n\n---\n\nthe task"
    assert captured["body"]["model"] == "qwen3:8b"
    assert result["response"] == "ok"
    assert result["model"] == "qwen3:8b"


def test_ask_local_ollama_omits_context_separator_when_context_empty():
    captured = {}

    def fake_urlopen(req, timeout):
        captured["body"] = json.loads(req.data)
        return _fake_response({"response": "ok"})

    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=fake_urlopen):
        local_ollama.ask_local_ollama(
            "http://127.0.0.1:11434", model="qwen3:8b", prompt="just the task", context="", timeout=30,
        )

    assert captured["body"]["prompt"] == "just the task"


def test_ask_local_ollama_always_disables_thinking_mode():
    # Regression guard: qwen3-family models hang generating an unbounded
    # <think> chain unless explicitly disabled -- confirmed live (a probe
    # call without this ran past 180s and had to be aborted).
    captured = {}

    def fake_urlopen(req, timeout):
        captured["body"] = json.loads(req.data)
        return _fake_response({"response": "ok"})

    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=fake_urlopen):
        local_ollama.ask_local_ollama(
            "http://127.0.0.1:11434", model="qwen3:8b", prompt="t", context="", timeout=30,
        )

    assert captured["body"]["think"] is False


def test_ask_local_ollama_passes_num_ctx_when_set():
    captured = {}

    def fake_urlopen(req, timeout):
        captured["body"] = json.loads(req.data)
        return _fake_response({"response": "ok"})

    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=fake_urlopen):
        local_ollama.ask_local_ollama(
            "http://127.0.0.1:11434", model="qwen3:8b", prompt="t", context="", timeout=30, num_ctx=8192,
        )

    assert captured["body"]["options"] == {"num_ctx": 8192}


def test_ask_local_ollama_extracts_telemetry_from_response():
    def fake_urlopen(req, timeout):
        return _fake_response({
            "response": "ok",
            "prompt_eval_count": 100,
            "eval_count": 50,
            "eval_duration": 500_000_000,
        })

    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=fake_urlopen):
        result = local_ollama.ask_local_ollama(
            "http://127.0.0.1:11434", model="qwen3:8b", prompt="t", context="", timeout=30,
        )

    assert result["telemetry"]["prompt_eval_count"] == 100
    assert result["telemetry"]["eval_count"] == 50
    assert result["telemetry"]["generation_tokens_per_second"] == 100.0


def test_ask_local_ollama_raises_local_ollama_error_when_unreachable():
    import urllib.error

    def fake_urlopen(req, timeout):
        raise urllib.error.URLError("connection refused")

    with mock.patch.object(local_ollama.urllib.request, "urlopen", side_effect=fake_urlopen):
        with pytest.raises(local_ollama.LocalOllamaError):
            local_ollama.ask_local_ollama(
                "http://127.0.0.1:11434", model="qwen3:8b", prompt="t", context="", timeout=30,
            )


def test_build_telemetry_never_fabricates_missing_fields():
    telemetry = local_ollama.build_telemetry({"response": "hi"})
    assert all(v is None for v in telemetry.values())
