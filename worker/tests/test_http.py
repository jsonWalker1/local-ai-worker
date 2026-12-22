"""The worker over real HTTP, with Ollama replaced by a fake."""
import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import worker as worker_mod  # noqa: E402

CONFIG = {
    "ollama_url": "http://127.0.0.1:1", "model": "m", "allowed_clients": ["127.0.0.1/32"],
    "max_prompt_chars": 100, "request_timeout_seconds": 1,
}


@pytest.fixture
def call():
    servers = []

    def _call(method, path, body=None, headers=None, **config):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), worker_mod.make_handler({**CONFIG, **config}))
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())

    yield _call
    for srv in servers:
        srv.shutdown()
        srv.server_close()


ASK = json.dumps({"prompt": "hi"})


def test_health(call):
    assert call("GET", "/health") == (200, {"status": "ok", "model": "m"})


@pytest.mark.parametrize("path", ["/health", "/anything"])
def test_other_clients_get_403_on_every_path(call, path):
    assert call("GET", path, allowed_clients=["10.0.0.0/8"])[0] == 403


def test_bad_requests_get_4xx(call):
    assert call("POST", "/ask_local_ai", "{")[0] == 400
    assert call("POST", "/ask_local_ai", b"\xff\xfe")[0] == 400
    assert call("POST", "/ask_local_ai", json.dumps({"prompt": "x", "model": 5}))[0] == 400
    assert call("POST", "/ask_local_ai", headers={"Content-Length": "abc"})[0] == 400
    assert call("POST", "/ask_local_ai", "x" * 401)[0] == 413


@pytest.mark.parametrize("exc", [
    TimeoutError("timed out"),
    http.client.RemoteDisconnected("closed"),
    json.JSONDecodeError("bad", "", 0),
])
def test_ollama_dying_mid_answer_returns_502(call, exc):
    with mock.patch.object(worker_mod, "call_ollama", side_effect=exc):
        status, body = call("POST", "/ask_local_ai", ASK)
    assert status == 502
    assert type(exc).__name__ in body["error"]
