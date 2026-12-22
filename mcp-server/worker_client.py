"""Thin HTTP client for the LAN AI worker. No filesystem or shell access here."""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request


class WorkerError(RuntimeError):
    pass


def ask_worker(
    worker_url: str,
    prompt: str,
    context: str,
    model: str | None,
    timeout: float,
    request_id: str | None = None,
) -> dict:
    url = worker_url.rstrip("/") + "/ask_local_ai"
    payload = {"prompt": prompt, "context": context}
    if model:
        payload["model"] = model
    if request_id:
        payload["request_id"] = request_id

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise WorkerError(f"worker returned HTTP {e.code}: {detail}") from e
    except (OSError, http.client.HTTPException) as e:
        # URLError is an OSError. A read timeout or a dropped connection while
        # waiting for the answer is not wrapped in URLError by urllib.
        raise WorkerError(
            f"could not reach worker at {url}: {type(e).__name__}: {e}"
        ) from e
    except ValueError as e:
        raise WorkerError(f"malformed JSON response from worker: {e}") from e
    if not isinstance(result, dict):
        raise WorkerError("malformed JSON response from worker: expected an object")
    return result
