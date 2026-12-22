#!/usr/bin/env python3
"""End-to-end smoke test: Mac -> LAN -> Linux worker -> Ollama -> response.

This exercises the same code path the MCP server uses (context_builder +
worker_client), without going through the MCP stdio protocol itself (that
part is Claude Code's job to drive; see README.md for how to verify it
interactively).

Usage:
    .venv/bin/python scripts/e2e_smoke_test.py [path/to/mcp-server/config.json]

Requires the worker to already be running on the Linux box and reachable,
and Ollama to have the configured model pulled.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "mcp-server"))

from context_builder import build_context  # noqa: E402
from server import load_config  # noqa: E402
from worker_client import WorkerError, ask_worker  # noqa: E402


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "mcp-server" / "config.json"
    print(f"Loading config from {config_path}")
    config = load_config(config_path)
    print(f"repo_root={config['repo_root']}  worker_url={config['worker_url']}")

    # Use this repo's own worker.py as a small, known piece of context.
    sample_path = Path(__file__).parent.parent / "worker" / "worker.py"
    repo_root = config["repo_root"]
    if sample_path.is_relative_to(repo_root):
        rel = str(sample_path.relative_to(repo_root))
        context_result = build_context(repo_root, [rel], max_total_bytes=20_000)
        context = context_result.text
    else:
        # config.repo_root isn't this project; just send a trivial inline context.
        context = "def add(a, b):\n    return a + b\n"

    prompt = "In one sentence, what does this code do?"
    print(f"\nSending prompt: {prompt!r}")
    print(f"Context length: {len(context)} chars")

    started = time.monotonic()
    try:
        result = ask_worker(
            config["worker_url"],
            prompt=prompt,
            context=context,
            model=None,
            timeout=config["request_timeout_seconds"],
        )
    except WorkerError as e:
        print(f"\nFAILED: {e}")
        sys.exit(1)

    elapsed = time.monotonic() - started
    print(f"\nWorker responded in {elapsed:.2f}s (worker-reported: {result.get('elapsed_seconds')}s)")
    print(f"Model: {result.get('model')}")
    print("\n--- response ---")
    print(result.get("response", "<empty>"))
    print("--- end response ---\n")
    print("SMOKE TEST PASSED: Mac -> MCP context builder -> LAN -> worker -> Ollama -> response OK")


if __name__ == "__main__":
    main()
