#!/usr/bin/env python3
"""End-to-end smoke test for the delegate_to_coworker tool itself: keyword
extraction -> repo_search -> context building -> real worker -> real Ollama.

Unlike scripts/e2e_smoke_test.py (which hand-builds context for a single
known file), this exercises the exact function Claude Code calls, against
the repo configured in mcp-server/config.json.

Usage:
    .venv/bin/python scripts/e2e_delegate_smoke_test.py [path/to/mcp-server/config.json]

Requires the worker to be running and reachable, and the configured model
to be pulled in Ollama.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "mcp-server"))

import server as server_mod  # noqa: E402


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "mcp-server" / "config.json"
    server_mod.CONFIG_PATH = config_path
    config = server_mod.get_config()
    print(f"repo_root={config['repo_root']}  worker_url={config['worker_url']}")

    result = server_mod.delegate_to_coworker(
        task="Give a one-paragraph summary of what this repository's README describes",
        task_type="summarize_module",
        scope="README",
    )

    print("\n--- delegate_to_coworker result ---")
    print(result)
    print("--- end result ---\n")

    if result.startswith("ERROR:"):
        print("SMOKE TEST FAILED: coworker call returned an error")
        sys.exit(1)

    print(f"Delegation log written to: {config['log_path']}")
    print("SMOKE TEST PASSED: task -> keyword search -> context -> LAN -> worker -> Ollama -> response OK")


if __name__ == "__main__":
    main()
