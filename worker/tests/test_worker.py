import json
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import worker as worker_mod  # noqa: E402


def test_ip_allowed_accepts_cidr_member():
    assert worker_mod.ip_allowed("192.168.0.42", ["192.168.0.0/24"])


def test_ip_allowed_rejects_outside_cidr():
    assert not worker_mod.ip_allowed("10.0.0.5", ["192.168.0.0/24"])


def test_ip_allowed_fails_closed_on_empty_allowlist():
    assert not worker_mod.ip_allowed("127.0.0.1", [])


def test_ip_allowed_fails_closed_on_garbage_ip():
    assert not worker_mod.ip_allowed("not-an-ip", ["192.168.0.0/24"])


def test_ip_allowed_ignores_unparsable_entries_but_still_matches_good_ones():
    assert worker_mod.ip_allowed("127.0.0.1", ["not-a-cidr", "127.0.0.1/32"])


def test_validate_payload_requires_prompt():
    ok, err, combined = worker_mod.validate_payload({}, max_prompt_chars=1000)
    assert not ok
    assert "prompt" in err


def test_validate_payload_rejects_non_string_context():
    ok, err, combined = worker_mod.validate_payload(
        {"prompt": "hi", "context": 123}, max_prompt_chars=1000
    )
    assert not ok
    assert "context" in err


def test_validate_payload_combines_context_and_prompt():
    ok, err, combined = worker_mod.validate_payload(
        {"prompt": "explain this", "context": "def foo(): pass"}, max_prompt_chars=1000
    )
    assert ok
    assert "def foo" in combined
    assert "explain this" in combined


def test_validate_payload_enforces_max_length():
    ok, err, combined = worker_mod.validate_payload(
        {"prompt": "x" * 50}, max_prompt_chars=10
    )
    assert not ok
    assert "exceeds" in err


def test_call_ollama_posts_expected_body_and_parses_response():
    fake_response_json = json.dumps({"response": "hello world"}).encode("utf-8")

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return fake_response_json

    with mock.patch.object(worker_mod.urllib.request, "urlopen", return_value=FakeResp()) as m:
        result = worker_mod.call_ollama("http://127.0.0.1:11434", "test-model", "hi", timeout=5)

    assert result == {"response": "hello world"}
    called_req = m.call_args[0][0]
    assert called_req.full_url == "http://127.0.0.1:11434/api/generate"
    sent_body = json.loads(called_req.data)
    assert sent_body == {"model": "test-model", "prompt": "hi", "stream": False}


def test_call_ollama_passes_num_ctx_when_set():
    fake_response_json = json.dumps({"response": "hi"}).encode("utf-8")

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return fake_response_json

    with mock.patch.object(worker_mod.urllib.request, "urlopen", return_value=FakeResp()) as m:
        worker_mod.call_ollama(
            "http://127.0.0.1:11434", "test-model", "hi", timeout=5, num_ctx=8192
        )

    sent_body = json.loads(m.call_args[0][0].data)
    assert sent_body["options"] == {"num_ctx": 8192}


def test_call_ollama_omits_options_when_num_ctx_not_set():
    fake_response_json = json.dumps({"response": "hi"}).encode("utf-8")

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return fake_response_json

    with mock.patch.object(worker_mod.urllib.request, "urlopen", return_value=FakeResp()) as m:
        worker_mod.call_ollama("http://127.0.0.1:11434", "test-model", "hi", timeout=5)

    sent_body = json.loads(m.call_args[0][0].data)
    assert "options" not in sent_body


def test_load_config_rejects_missing_required_keys(tmp_path):
    bad_config = tmp_path / "config.json"
    bad_config.write_text(json.dumps({"bind_host": "0.0.0.0"}))
    with pytest.raises(ValueError):
        worker_mod.load_config(bad_config)


def test_load_config_fills_defaults(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bind_host": "0.0.0.0",
                "bind_port": 8787,
                "ollama_url": "http://127.0.0.1:11434",
                "model": "m",
                "allowed_clients": ["127.0.0.1/32"],
            }
        )
    )
    config = worker_mod.load_config(cfg_path)
    assert config["request_timeout_seconds"] == 300
    assert config["max_prompt_chars"] == 400_000


# --- build_telemetry ------------------------------------------------------


def test_build_telemetry_extracts_all_real_ollama_fields():
    ollama_response = {
        "response": "hello",
        "prompt_eval_count": 8421,
        "eval_count": 1187,
        "prompt_eval_duration": 123456789,
        "eval_duration": 456789012,
        "load_duration": 12345678,
        "total_duration": 600000000,
    }
    telemetry = worker_mod.build_telemetry(ollama_response)
    assert telemetry["prompt_eval_count"] == 8421
    assert telemetry["eval_count"] == 1187
    assert telemetry["prompt_eval_duration"] == 123456789
    assert telemetry["eval_duration"] == 456789012
    assert telemetry["load_duration"] == 12345678
    assert telemetry["total_duration"] == 600000000
    # 1187 tokens / (456789012 / 1e9) seconds
    assert telemetry["generation_tokens_per_second"] == round(1187 / (456789012 / 1e9), 2)


def test_build_telemetry_never_fabricates_missing_fields():
    # Old Ollama version, or a response shape that omits stats entirely.
    telemetry = worker_mod.build_telemetry({"response": "hello"})
    assert telemetry["prompt_eval_count"] is None
    assert telemetry["eval_count"] is None
    assert telemetry["prompt_eval_duration"] is None
    assert telemetry["eval_duration"] is None
    assert telemetry["load_duration"] is None
    assert telemetry["total_duration"] is None
    assert telemetry["generation_tokens_per_second"] is None


def test_build_telemetry_partial_fields_no_crash():
    # eval_count present but eval_duration missing -- must not divide by
    # None or crash; generation_tokens_per_second stays null.
    telemetry = worker_mod.build_telemetry({"eval_count": 100})
    assert telemetry["eval_count"] == 100
    assert telemetry["generation_tokens_per_second"] is None


def test_build_telemetry_guards_against_zero_duration():
    telemetry = worker_mod.build_telemetry({"eval_count": 100, "eval_duration": 0})
    assert telemetry["generation_tokens_per_second"] is None


def test_do_post_response_includes_request_id_and_telemetry(tmp_path):
    config = {
        "bind_host": "127.0.0.1",
        "bind_port": 0,
        "ollama_url": "http://127.0.0.1:11434",
        "model": "qwen2.5-coder:14b",
        "allowed_clients": ["127.0.0.1/32"],
        "request_timeout_seconds": 30,
        "max_prompt_chars": 400_000,
    }
    fake_ollama_result = {
        "response": "hi there",
        "prompt_eval_count": 10,
        "eval_count": 5,
        "eval_duration": 1_000_000_000,
    }
    with mock.patch.object(worker_mod, "call_ollama", return_value=fake_ollama_result):
        handler_cls = worker_mod.make_handler(config)

        class FakeHandler(handler_cls):
            def __init__(self):
                pass  # skip BaseHTTPRequestHandler's socket-based __init__

        h = FakeHandler()
        h.path = "/ask_local_ai"
        h.client_address = ("127.0.0.1", 12345)
        body = json.dumps({"prompt": "hi", "request_id": "req-123"}).encode()
        h.headers = {"Content-Length": str(len(body))}
        h.rfile = __import__("io").BytesIO(body)

        sent = {}

        def fake_send_json(status, payload):
            sent["status"] = status
            sent["payload"] = payload

        h._send_json = fake_send_json
        h.do_POST()

    assert sent["status"] == 200
    assert sent["payload"]["response"] == "hi there"
    assert sent["payload"]["request_id"] == "req-123"
    # Backward compatibility: the original three fields are still there.
    assert "model" in sent["payload"]
    assert "elapsed_seconds" in sent["payload"]
    assert sent["payload"]["telemetry"]["prompt_eval_count"] == 10
    assert sent["payload"]["telemetry"]["eval_count"] == 5


def test_do_post_ignores_non_string_request_id(tmp_path):
    config = {
        "bind_host": "127.0.0.1",
        "bind_port": 0,
        "ollama_url": "http://127.0.0.1:11434",
        "model": "qwen2.5-coder:14b",
        "allowed_clients": ["127.0.0.1/32"],
        "request_timeout_seconds": 30,
        "max_prompt_chars": 400_000,
    }
    with mock.patch.object(worker_mod, "call_ollama", return_value={"response": "hi"}):
        handler_cls = worker_mod.make_handler(config)

        class FakeHandler(handler_cls):
            def __init__(self):
                pass

        h = FakeHandler()
        h.path = "/ask_local_ai"
        h.client_address = ("127.0.0.1", 12345)
        body = json.dumps({"prompt": "hi", "request_id": 12345}).encode()  # wrong type
        h.headers = {"Content-Length": str(len(body))}
        h.rfile = __import__("io").BytesIO(body)

        sent = {}
        h._send_json = lambda status, payload: sent.update(status=status, payload=payload)
        h.do_POST()

    assert sent["payload"]["request_id"] is None
