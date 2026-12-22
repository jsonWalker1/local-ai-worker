#!/usr/bin/env python3
"""Pretty-print the delegation log so you can eyeball whether/how Claude is
actually using delegate_to_coworker.

This does NOT compute a "usefulness score" -- there isn't a reliable
automatic way to tell whether Claude's follow-up actually used the result
well. Read the printed calls next to the corresponding Claude Code
transcript and judge by eye.

Usage:
    .venv/bin/python scripts/show_delegation_log.py [path/to/delegations.jsonl]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DEFAULT_LOG = ROOT / "mcp-server" / "logs" / "delegations.jsonl"


def main():
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG
    if not log_path.exists():
        print(f"No log at {log_path} -- delegate_to_coworker has not been called yet.")
        return

    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    print(f"{len(records)} delegation call(s) in {log_path}\n")

    by_type: dict[str, int] = {}
    for r in records:
        by_type[r.get("task_type", "?")] = by_type.get(r.get("task_type", "?"), 0) + 1

    print("By task_type:")
    for t, count in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {t}: {count}")
    print()

    for i, r in enumerate(records, 1):
        status = "OK" if r.get("success") else f"FAILED ({r.get('error')})"
        print(f"[{i}] {r.get('timestamp')}  task_type={r.get('task_type')}  {status}")
        print(f"    task: {r.get('task')}")
        print(f"    scope: {r.get('scope')}  keywords: {r.get('keywords_used')}")
        print(f"    files_examined ({len(r.get('files_examined') or [])}): {r.get('files_examined')}")
        print(f"    context_bytes={r.get('context_bytes')}  elapsed={r.get('elapsed_seconds')}s")
        print()


if __name__ == "__main__":
    main()
