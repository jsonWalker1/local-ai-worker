"""Direct local-Ollama backend for the LAN-unavailable fallback path.

There is no separate "local worker" process on the Mac -- when the LAN
worker is unreachable, the MCP server talks to a local Ollama instance
(127.0.0.1) directly. This module mirrors worker.py's request/telemetry
shape (same combine-prompt-and-context formula, same telemetry fields) so
callers in server.py see an identical response shape regardless of which
backend answered.

Deliberately NOT imported from worker.py, and does not import worker.py:
worker.py must stay a dependency-free, independently-deployable script for
the Linux box, and this module has nothing to do with that machine. The
~25 lines of telemetry-extraction logic are duplicated rather than shared
across that deployment boundary -- see server.py's classify_error for the
one other place backend-specific logic is intentionally kept local rather
than abstracted.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request


class LocalOllamaError(RuntimeError):
    pass


def build_telemetry(result: dict) -> dict:
    """Identical logic to worker.py's build_telemetry -- see there for the
    rationale. Never fabricates a value; missing fields stay null."""
    prompt_eval_count = result.get("prompt_eval_count")
    eval_count = result.get("eval_count")
    prompt_eval_duration = result.get("prompt_eval_duration")
    eval_duration = result.get("eval_duration")
    load_duration = result.get("load_duration")
    total_duration = result.get("total_duration")

    generation_tokens_per_second = None
    if eval_count is not None and eval_duration:
        seconds = eval_duration / 1e9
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


def ask_local_ollama(
    ollama_url: str,
    model: str,
    prompt: str,
    context: str,
    timeout: float,
    num_ctx: int | None = None,
) -> dict:
    """Call local Ollama's /api/generate directly. Raises LocalOllamaError
    on any failure (unreachable, HTTP error, malformed response)."""
    combined = prompt if not context else f"{context}\n\n---\n\n{prompt}"
    # think=False: some local models (e.g. qwen3) are hybrid-reasoning models
    # that otherwise emit an unbounded internal <think> chain before
    # answering -- confirmed directly on this Mac earlier (a probe call
    # with thinking enabled ran past 180s and had to be aborted; the same
    # call with think=False completed in ~64s). Ollama ignores this option
    # for models that don't support it, so it's safe to always send.
    request_body: dict = {"model": model, "prompt": combined, "stream": False, "think": False}
    if num_ctx:
        request_body["options"] = {"num_ctx": num_ctx}
    body = json.dumps(request_body).encode("utf-8")
    req = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise LocalOllamaError(f"local Ollama returned HTTP {e.code}: {detail}") from e
    except (OSError, http.client.HTTPException) as e:
        raise LocalOllamaError(
            f"could not reach local Ollama at {ollama_url}: {type(e).__name__}: {e}"
        ) from e
    elapsed = time.monotonic() - started

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LocalOllamaError(f"malformed response from local Ollama: {e}") from e

    return {
        "response": result.get("response", ""),
        "model": model,
        "elapsed_seconds": round(elapsed, 2),
        "telemetry": build_telemetry(result),
    }
