#!/usr/bin/env python3
"""
LAN AI worker: a thin, stdlib-only HTTP service that sits in front of a local
Ollama instance.

Security model (see README.md):
  - Ollama itself is never exposed off-box; only this process talks to it,
    over 127.0.0.1.
  - This process only relays a prompt string to Ollama's /api/generate and
    returns the text response. It never executes commands, never touches the
    filesystem beyond reading its own config file, and never accepts
    instructions to do either.
  - Requests are only accepted from client IPs/CIDRs in `allowed_clients`.
  - Request size is capped to avoid unbounded memory/context blowups.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.json"

log = logging.getLogger("ai_worker")


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)

    required = ["bind_host", "bind_port", "ollama_url", "model", "allowed_clients"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f"config missing required keys: {missing}")

    config.setdefault("request_timeout_seconds", 300)
    config.setdefault("max_prompt_chars", 400_000)
    config.setdefault("log_file", None)
    return config


def ip_allowed(client_ip: str, allowed_cidrs: list[str]) -> bool:
    """Return True if client_ip falls inside any of allowed_cidrs.

    Fails closed: an unparsable client IP or an empty allowlist is rejected.
    """
    if not allowed_cidrs:
        return False
    try:
        addr = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    for cidr in allowed_cidrs:
        try:
            if addr in ipaddress.ip_network(cidr, strict=False):
                return True
        except ValueError:
            log.warning("ignoring unparsable allowlist entry: %s", cidr)
    return False


def validate_payload(data: dict, max_prompt_chars: int) -> tuple[bool, str, str]:
    """Validate the incoming JSON body.

    Returns (ok, error_message, combined_prompt_text).
    """
    if not isinstance(data, dict):
        return False, "request body must be a JSON object", ""

    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return False, "'prompt' is required and must be a non-empty string", ""

    context = data.get("context") or ""
    if not isinstance(context, str):
        return False, "'context' must be a string if provided", ""

    combined = prompt if not context else f"{context}\n\n---\n\n{prompt}"

    if len(combined) > max_prompt_chars:
        return (
            False,
            f"combined prompt+context is {len(combined)} chars, "
            f"exceeds max_prompt_chars={max_prompt_chars}",
            "",
        )
    return True, "", combined


def build_telemetry(result: dict) -> dict:
    """Extract Ollama's real per-request stats from its /api/generate response.

    Never fabricates a value: any field Ollama didn't return is null, not
    estimated. `generation_tokens_per_second` is the one derived value, and
    it's only computed when both eval_count and eval_duration are present
    and eval_duration is positive.
    """
    prompt_eval_count = result.get("prompt_eval_count")
    eval_count = result.get("eval_count")
    prompt_eval_duration = result.get("prompt_eval_duration")
    eval_duration = result.get("eval_duration")
    load_duration = result.get("load_duration")
    total_duration = result.get("total_duration")

    generation_tokens_per_second = None
    if eval_count is not None and eval_duration:
        seconds = eval_duration / 1e9  # Ollama durations are nanoseconds
        if seconds > 0:
            generation_tokens_per_second = round(eval_count / seconds, 2)

    return {
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "prompt_eval_duration": prompt_eval_duration,
        "eval_duration": eval_duration,
        "load_duration": load_duration,
        "total_duration": total_duration,
        "generation_tokens_per_second": generation_tokens_per_second,
    }


def call_ollama(
    ollama_url: str, model: str, prompt: str, timeout: float, num_ctx: int | None = None
) -> dict:
    """Call Ollama's /api/generate (non-streaming) and return its parsed JSON.

    num_ctx sets the model's context window in tokens. Ollama silently
    truncates whatever doesn't fit, so if callers start sending multi-file
    context (see mcp-server/repo_search.py), num_ctx needs to be raised to
    match -- otherwise a lot of the context you thought you sent is dropped
    without any error.
    """
    url = ollama_url.rstrip("/") + "/api/generate"
    request_body: dict = {"model": model, "prompt": prompt, "stream": False}
    if num_ctx:
        request_body["options"] = {"num_ctx": num_ctx}
    body = json.dumps(request_body).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw)


def make_handler(config: dict):
    class Handler(BaseHTTPRequestHandler):
        server_version = "AIWorker/0.1"
        timeout = 30  # drop clients that connect but never finish their request

        def log_message(self, fmt, *args):  # route stdlib logging through `logging`
            log.info("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_allowed(self) -> bool:
            client_ip = self.client_address[0]
            if not ip_allowed(client_ip, config["allowed_clients"]):
                log.warning("rejected request from disallowed client %s", client_ip)
                self._send_json(403, {"error": "client not allowed"})
                return False
            return True

        def do_GET(self):
            if not self._check_allowed():
                return
            if self.path != "/health":
                self._send_json(404, {"error": "not found"})
                return
            self._send_json(200, {"status": "ok", "model": config["model"]})

        def do_POST(self):
            if not self._check_allowed():
                return
            if self.path != "/ask_local_ai":
                self._send_json(404, {"error": "not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            # Hard cap on raw body size, independent of the char-count check,
            # so we never even fully buffer a runaway request.
            max_body_bytes = config["max_prompt_chars"] * 4
            if length <= 0 or length > max_body_bytes:
                self._send_json(413, {"error": "request body missing or too large"})
                return

            raw = self.rfile.read(length)
            try:
                data = json.loads(raw)
            except ValueError:  # bad JSON or not UTF-8
                self._send_json(400, {"error": "invalid JSON"})
                return

            ok, err, combined_prompt = validate_payload(data, config["max_prompt_chars"])
            if not ok:
                self._send_json(400, {"error": err})
                return

            model = data.get("model") or config["model"]
            if not isinstance(model, str):
                self._send_json(400, {"error": "'model' must be a string if provided"})
                return
            # Optional, caller-supplied correlation id (see mcp-server/server.py) --
            # purely for log correlation across machines; never required, never
            # validated beyond "is it a string", never used in any decision here.
            request_id = data.get("request_id")
            if not isinstance(request_id, str):
                request_id = None

            started = time.monotonic()
            try:
                result = call_ollama(
                    config["ollama_url"],
                    model,
                    combined_prompt,
                    timeout=config["request_timeout_seconds"],
                    num_ctx=config.get("num_ctx"),
                )
            except (OSError, http.client.HTTPException, ValueError) as e:
                # Covers a refused connection, a timeout or drop while the model
                # is still answering, and a response that is not JSON.
                log.error("ollama call failed: request_id=%s: %r", request_id, e)
                self._send_json(502, {"error": f"ollama call failed: {type(e).__name__}: {e}"})
                return
            elapsed = time.monotonic() - started

            log.info(
                "served request: request_id=%s model=%s prompt_chars=%d elapsed=%.2fs",
                request_id,
                model,
                len(combined_prompt),
                elapsed,
            )
            self._send_json(
                200,
                {
                    "response": result.get("response", ""),
                    "model": model,
                    "elapsed_seconds": round(elapsed, 2),
                    "request_id": request_id,
                    "telemetry": build_telemetry(result),
                },
            )

    return Handler


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    config = load_config(config_path)

    handlers = [logging.StreamHandler()]
    if config.get("log_file"):
        handlers.append(logging.FileHandler(config["log_file"]))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(message)s")

    server = ThreadingHTTPServer((config["bind_host"], config["bind_port"]), make_handler(config))
    log.info(
        "ai worker listening on %s:%d, proxying to %s (model=%s), allowed_clients=%s",
        config["bind_host"],
        config["bind_port"],
        config["ollama_url"],
        config["model"],
        config["allowed_clients"],
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
