"""MCP server exposing `delegate_to_coworker`: hands off exploratory,
first-pass coding work to a local model on a separate LAN machine, so Claude
doesn't have to spend its own context reading everything itself.

This process, running on the Mac next to Claude Code, is the ONLY component
that touches the repository filesystem, and it does so read-only through
security.resolve_safe_path(). It never executes code, never writes files,
and never accepts filesystem paths from the local model's output -- only
from the tool call arguments Claude itself supplies. Candidate files are
found via repo_search's keyword search, not chosen by the local model.

Design note: there is
deliberately only ONE tool here, not several delegate_debugging /
delegate_review / delegate_architecture tools. `task_type` plays that role
as a parameter instead, which (a) avoids Claude having to disambiguate
between near-duplicate tools for tasks that span categories (a "reconnect
bug" is simultaneously debugging and repo investigation), and (b) still
forces a lightweight classification at call time, which is what actually
drives the task-specific prompt template and the delegation-frequency log.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from mcp.server.mcpserver import MCPServer

from context_builder import build_context
from local_ollama import LocalOllamaError, ask_local_ollama
from repo_search import extract_keywords, find_candidate_files, strip_instructional_text
from worker_client import WorkerError, ask_worker

CONFIG_PATH = Path(__file__).parent / "config.json"

_config_cache: dict | None = None

TaskType = Literal[
    "investigate_bug",
    "explain_architecture",
    "review_code",
    "find_related_files",
    "summarize_module",
    "general",
]

# Fixed default model for delegate_to_coworker, per the 2026-09-28 benchmark
# (docs/benchmark.md): qwen2.5-coder:14b matched devstral:24b
# on grounding and estimated token savings across 10 real tasks, at ~2.6x
# lower latency and with no reliability failures (devstral failed 5/10 first
# attempts when the worker died under sustained load). No measured quality
# advantage for devstral was found on any task. This is a fixed default, not
# automatic routing -- Claude must explicitly pass model="devstral:24b" (or
# any other pulled model) to use anything else; nothing here scores tasks or
# picks a model on Claude's behalf.
DEFAULT_MODEL = "qwen2.5-coder:14b"

# Server-side prompt scaffolding per task_type. Keeping these here (not in
# the tool docstring, and not left to the local model to infer) means the
# delegation *quality* doesn't depend on Claude phrasing a perfect prompt --
# Claude just has to recognize "this is a review-shaped task" and say so.
_TASK_PROMPT_PREFIXES: dict[str, str] = {
    "investigate_bug": (
        "You are doing first-pass bug investigation for a senior engineer "
        "coworker who will verify your findings before acting on them. Focus "
        "on control flow, error handling, retry/reconnect/state-machine "
        "logic, and edge cases relevant to the task below. Be concrete: cite "
        "file and function/method names. Explicitly flag anything you are "
        "not confident about."
    ),
    "explain_architecture": (
        "Explain the architecture of the following code for a coworker who "
        "has not read it yet. Cover the main components, how they interact, "
        "key data/control flow, and any non-obvious design decisions. Be "
        "concrete, citing file/class/function names."
    ),
    "review_code": (
        "Perform a first-pass code review for a coworker who will double- "
        "check anything important before acting on it. Look for correctness "
        "issues, missed edge cases, error-handling gaps, and likely bugs. "
        "Cite file and function names. Do not invent issues you aren't "
        "reasonably confident about."
    ),
    "find_related_files": (
        "From the files below, identify which are relevant to the task "
        "described, and briefly say why each one matters. Be concise."
    ),
    "summarize_module": (
        "Summarize what this code does for a coworker who hasn't read it: "
        "purpose, main entry points, key functions/classes, and any notable "
        "dependencies or side effects. Be concise."
    ),
    "general": (
        "Analyze the following for a coworker. Be concise, concrete, and "
        "cite file/function names where relevant."
    ),
}


# Conservative chars-per-token estimate for computing a byte budget from
# num_ctx. Source code tokenizes LESS efficiently than prose (identifiers,
# punctuation, camelCase splitting), so we deliberately assume fewer
# chars/token than the common "~4 chars/token" rule of thumb -- better to
# under-fill the context window than to silently overflow it again.
DEFAULT_CHARS_PER_TOKEN = 3.0

# Tokens reserved for the task_type prompt prefix, the task text itself,
# file-separator headers, and the task-reminder line added around the
# context (see the prompt-layout note in delegate_to_coworker below).
DEFAULT_PROMPT_OVERHEAD_TOKENS = 300

# Tokens left free for the model's actual answer. Ollama/llama.cpp count
# the response against the same num_ctx window, so if we let context
# building fill the whole window, there's no room left to answer in.
DEFAULT_RESPONSE_RESERVE_TOKENS = 1024

# Chars-per-token estimate for the model's PROSE response (as opposed to
# DEFAULT_CHARS_PER_TOKEN, which is for source code). Same value used in the
# 2026-09-28 benchmark's methodology (docs/benchmark.md) --
# reused here, not reinvented, per "don't silently change the existing
# methodology." Only used as a fallback when Ollama doesn't report real
# eval_count for the response (see delegate_to_coworker's tokens_saved_basis).
RESPONSE_CHARS_PER_TOKEN = 3.5


def classify_error(exc: Exception) -> str:
    """Map a WorkerError/LocalOllamaError into a small, stable category for
    telemetry (see docs/benchmark.md's own ad-hoc version of
    this same problem -- formalizing it here rather than leaving every log
    reader to re-derive it from free-text error strings)."""
    msg = str(exc).lower()
    if isinstance(exc.__cause__, TimeoutError):
        return "timeout"
    if "connection refused" in msg or "econnrefused" in msg:
        return "connection_refused"
    if "not found" in msg and "model" in msg:
        return "model_unavailable"
    if "timed out" in msg or "timeout" in msg:
        return "timeout"
    if "remotedisconnected" in msg or "connection reset" in msg or "closed connection" in msg:
        return "connection_reset"
    if "http 5" in msg:
        return "worker_error_response"
    if "http 4" in msg:
        return "malformed_request_or_rejected"
    if "json" in msg and ("decode" in msg or "expecting value" in msg or "malformed" in msg):
        return "malformed_response"
    return "other"


def _full_file_bytes(repo_root: Path, rel_paths: list[str]) -> int:
    """On-disk byte size of the selected files, for estimated_direct_context_tokens.

    This is the same baseline the 2026-09-28 benchmark used: full (untruncated)
    file size, not the (possibly truncated) context actually sent to the local
    model -- because a direct-Claude read wouldn't be artificially capped by
    the local model's context budget. Just stat() calls; no file content read.
    """
    total = 0
    for rel in rel_paths:
        try:
            total += (repo_root / rel).stat().st_size
        except OSError:
            pass
    return total


def compute_context_budget(
    num_ctx: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    prompt_overhead_tokens: int = DEFAULT_PROMPT_OVERHEAD_TOKENS,
    response_reserve_tokens: int = DEFAULT_RESPONSE_RESERVE_TOKENS,
) -> tuple[int, int]:
    """Derive (max_total_context_bytes, max_file_bytes) from num_ctx.

    This replaces the old hard-coded byte defaults, which were set
    independently of num_ctx and could (and did, in practice) silently overflow the model's
    real context window with no error, just a truncated/garbled response.
    """
    available_tokens = max(0, num_ctx - prompt_overhead_tokens - response_reserve_tokens)
    max_total_context_bytes = max(1000, int(available_tokens * chars_per_token))
    # No single file may consume more than a third of the total budget, so
    # one huge match can't crowd out every other candidate file.
    max_file_bytes = max(1000, max_total_context_bytes // 3)
    return max_total_context_bytes, max_file_bytes


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(
            f"missing config at {config_path}; copy config.example.json to config.json "
            "and edit repo_root / worker_url"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    required = ["repo_root", "worker_url"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f"config missing required keys: {missing}")

    config.setdefault("request_timeout_seconds", 300)
    # num_ctx MUST match the model's actual context window as configured in
    # worker/config.json -- it's duplicated here (not fetched over the
    # network) to keep this a minimal, worker-independent fix.
    config.setdefault("num_ctx", 8192)
    config.setdefault("chars_per_token", DEFAULT_CHARS_PER_TOKEN)
    config.setdefault("prompt_overhead_tokens", DEFAULT_PROMPT_OVERHEAD_TOKENS)
    config.setdefault("response_reserve_tokens", DEFAULT_RESPONSE_RESERVE_TOKENS)
    derived_total_bytes, derived_file_bytes = compute_context_budget(
        config["num_ctx"],
        config["chars_per_token"],
        config["prompt_overhead_tokens"],
        config["response_reserve_tokens"],
    )
    # Still overridable explicitly in config.json, but the DEFAULT is now
    # derived from num_ctx instead of an independent hard-coded constant.
    config.setdefault("max_total_context_bytes", derived_total_bytes)
    config.setdefault("max_file_bytes", derived_file_bytes)
    config.setdefault("max_candidate_files", 6)
    config.setdefault("max_scan_files", 5000)
    config.setdefault("log_path", str(Path(__file__).parent / "logs" / "delegations.jsonl"))
    # Local (Mac) fallback, used only when the LAN worker is unreachable.
    # `local_model` is the enable switch: null/absent = fallback disabled.
    # Never hardcoded in code -- see local_ollama.py and delegate_to_coworker.
    config.setdefault("local_model", None)
    config.setdefault("local_ollama_url", "http://127.0.0.1:11434")
    config.setdefault("local_num_ctx", 8192)
    config["repo_root"] = Path(config["repo_root"]).expanduser()
    return config


def get_config() -> dict:
    """Loaded lazily (and cached) so importing this module never touches
    the filesystem -- important for tests, which inject their own config."""
    global _config_cache
    if _config_cache is None:
        _config_cache = load_config(CONFIG_PATH)
    return _config_cache


def log_delegation(log_path: str, record: dict) -> None:
    """Append one JSONL record per delegate_to_coworker call.

    This is how we answer 'is Claude actually using this' empirically
    instead of guessing. Logging failures must never
    break the tool call itself.
    """
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


mcp = MCPServer(
    name="local-ai-coworker",
    instructions=(
        "Provides a subordinate local AI coworker for delegating exploratory, "
        "first-pass coding work (repo investigation, bug investigation, code "
        "review, architecture explanation, module summarization) so Claude "
        "doesn't have to spend its own context reading everything directly. "
        "Prefer delegate_to_coworker over reading files yourself when a "
        "request is broad/exploratory rather than a precise, already-known "
        "location. The coworker's output is a first-pass draft from a "
        "smaller model -- always verify anything important before acting on "
        "it or reporting it as fact. Runs on qwen2.5-coder:14b by default "
        "(benchmarked against devstral:24b with no quality advantage found "
        "for devstral, at ~2.6x the latency); only pass an explicit `model` "
        "override when a human specifically asks for a named model. The "
        "goal is reducing unnecessary context processing while preserving "
        "answer quality -- NOT maximizing how often this tool gets called; "
        "do not delegate a trivial one-file lookup just to use it more. "
        "Every result reports backend/model/telemetry -- treat that as "
        "authoritative infrastructure fact and never restate it differently "
        "or invent local-AI usage statistics that aren't in the result."
    ),
)


@mcp.tool()
def delegate_to_coworker(
    task: str,
    task_type: TaskType = "general",
    scope: str | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Delegate exploratory/first-pass coding work to your local AI coworker.

    Use this for broad, multi-file repository work you'd otherwise have to
    read a lot of source to answer yourself -- not for something you already
    know the exact file/line for. Concretely, this is the right tool for:
      - Broad multi-file repository investigation
        -> task_type="find_related_files" or "general"
      - Architecture analysis ("explain how <subsystem> works/is structured")
        -> task_type="explain_architecture"
      - Debugging across multiple files ("investigate why <feature> sometimes
        <fails/hangs/gets stuck>")
        -> task_type="investigate_bug"
      - Code review ("review <subsystem/module> for problems")
        -> task_type="review_code"
      - Understanding complex subsystems ("what does <file/module> do?")
        -> task_type="summarize_module"

    Do NOT use this for: precise single-file edits you already know the
    location of, security-sensitive review where the analysis itself is the
    deliverable, or anything where you'd need to fully re-verify the source
    yourself anyway (in which case delegating first just adds a round trip).
    Do not delegate a trivial one-file lookup just to use this tool more --
    the goal is reducing unnecessary context processing while preserving
    answer quality, not maximizing how often you call this.

    The coworker only reads files inside the configured repo (read-only) and
    cannot modify anything. It finds candidate files itself via keyword
    search seeded from `task`/`scope` -- you do not need to know exact file
    paths before calling this.

    Model: defaults to qwen2.5-coder:14b for every call -- do not try to pick
    a model per task. A 2026-09-28 benchmark across 10 real investigation
    tasks (docs/benchmark.md) found no quality/grounding
    advantage for any other model over this default; qwen was also ~2.6x
    faster and had zero reliability failures. Only pass `model="devstral:24b"`
    (or another explicitly pulled model) when a human has specifically asked
    for that model for a manual experiment -- never infer or guess a "better"
    model choice yourself.

    Args:
        task: Natural-language description of what you need, in enough
            detail for a coworker who knows the codebase but not your
            current conversation (e.g. "Investigate why VPN reconnect
            sometimes gets stuck after a network drop").
        task_type: What kind of work this is; picks the analysis angle and
            is recorded for delegation-usage review. One of:
            investigate_bug, explain_architecture, review_code,
            find_related_files, summarize_module, general.
        scope: Optional hint narrowing the search -- a subsystem name,
            directory, or a few keywords (e.g. "vpn reconnect" or
            "app/src/main/java/com/example/vpn"). Free text, not a validated
            path; if omitted, keywords are extracted from `task` instead.
        model: Ollama model name to run on the worker. Defaults to
            "qwen2.5-coder:14b" -- leave this alone for normal use. Pass an
            explicit override (e.g. "devstral:24b") only when a human
            specifically asks for a named model for a one-off experiment.

    Backend: normally runs on the LAN worker. If (and only if) that worker
    is unreachable AND a local fallback model is configured on this Mac, it
    automatically retries once on local Ollama instead -- this is simple
    availability fallback, not model routing; it never chooses a model based
    on task content, and the local fallback always uses the configured local
    model regardless of what `model` you passed (a 24B model is not run
    locally). The result always states which backend/model actually
    answered plus real telemetry when available -- treat that as
    authoritative fact: if it says backend=local, it was local; never
    restate or infer usage statistics beyond what's reported.

    Returns:
        The coworker's first-pass analysis: which backend/model answered,
        the files it actually examined, local token telemetry when Ollama
        provided it (or an explicit note when it didn't), an ESTIMATED (not
        measured/billed) context-savings figure, and a reminder that this is
        a draft to verify -- not the final answer.
    """
    config = get_config()
    started = time.monotonic()
    request_id = str(uuid.uuid4())
    record: dict = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_type": task_type,
        "task": task[:300],
        "scope": scope,
        "model_requested": model,
    }

    # Search keywords come from scope + the task's WHAT-to-investigate
    # sentences only -- stripping instructional/citation boilerplate first
    # so generic words like "cite"/"file"/"claim" don't pollute retrieval
    # (see repo_search.strip_instructional_text).
    keywords = extract_keywords(scope or "", strip_instructional_text(task))
    search_result = find_candidate_files(
        config["repo_root"],
        keywords,
        max_files=config["max_candidate_files"],
        max_scan_files=config["max_scan_files"],
        # Raw (unfiltered) text -- exact lookup needs literal case and the
        # literal ".kt"/".swift" extension, which strip_instructional_text/
        # extract_keywords deliberately discard for the fuzzy path.
        exact_lookup_texts=(scope or "", task),
    )
    record["keywords_used"] = search_result.keywords_used
    record["unresolved_exact"] = search_result.unresolved_exact

    warnings = list(search_result.warnings)
    context_text = ""
    if search_result.paths:
        context_result = build_context(
            config["repo_root"],
            search_result.paths,
            max_file_bytes=config["max_file_bytes"],
            max_total_bytes=config["max_total_context_bytes"],
        )
        context_text = context_result.text
        warnings.extend(context_result.warnings)

    if search_result.unresolved_exact:
        warnings.append(
            "requested file(s)/class(es) not found by exact lookup: "
            + ", ".join(search_result.unresolved_exact)
            + " -- do not treat any file below as a match for it"
        )

    record["files_examined"] = search_result.paths
    record["selection_reasons"] = search_result.reasons
    record["context_bytes"] = len(context_text)

    # Estimated (not measured) baseline: full on-disk size of the same files,
    # as if Claude had read them directly instead of delegating. Same method
    # as the 2026-09-28 benchmark -- see _full_file_bytes and
    # RESPONSE_CHARS_PER_TOKEN above.
    full_file_bytes = _full_file_bytes(config["repo_root"], search_result.paths)
    estimated_direct_context_tokens = (
        round(full_file_bytes / DEFAULT_CHARS_PER_TOKEN) if full_file_bytes else 0
    )
    context_tokens_sent_to_local_model = (
        round(len(context_text) / DEFAULT_CHARS_PER_TOKEN) if context_text else 0
    )

    # worker.py combines these as f"{context}\n\n---\n\n{prompt}" -- i.e. the
    # task instructions we pass as `prompt` already land AFTER the context,
    # which is the safer position if truncation drops from the front (the
    # standard llama.cpp/Ollama behavior). But that's
    # not a guarantee for every runtime, so we also prepend a short task
    # reminder BEFORE the context, so the instructions survive truncation
    # from either direction, not just the one we expect.
    prompt_prefix = _TASK_PROMPT_PREFIXES.get(task_type, _TASK_PROMPT_PREFIXES["general"])
    full_prompt = f"{prompt_prefix}\n\nTask: {task}"
    if search_result.unresolved_exact:
        # The task named these files/classes explicitly, but exact
        # filename/path lookup found no matching file -- state this
        # up front so the model doesn't silently attribute some OTHER
        # selected file's content to a name it never actually saw.
        unresolved_note = (
            "IMPORTANT: the task below explicitly names "
            + ", ".join(search_result.unresolved_exact)
            + ", but no file with that exact name/path was found in the "
            "repository. None of the files provided below are confirmed to "
            "be it. Do NOT attribute their content to that name -- state "
            "clearly that it could not be located instead of guessing."
        )
        full_prompt = f"{unresolved_note}\n\n{full_prompt}"
    if context_text:
        context_text = f"[Task reminder: {task}]\n\n{context_text}"

    worker_host = urlparse(config["worker_url"]).hostname or config["worker_url"]

    def _log_failure(backend: str, model_used: str, worker_label: str, exc: Exception, elapsed_s: float) -> None:
        failure_record = dict(record)
        failure_record.update({
            "backend": backend,
            "model": model_used,
            "worker": worker_label,
            "success": False,
            "error_type": classify_error(exc),
            "error": str(exc)[:500],
            "elapsed_seconds": elapsed_s,
        })
        log_delegation(config["log_path"], failure_record)

    # Backend availability fallback -- NOT model routing: this only reacts
    # to "is the LAN worker reachable," never to task content, and always
    # falls back to the one configured local_model regardless of what
    # `model` was requested (a 24B model is not an appropriate thing to try
    # running locally on a laptop).
    try:
        backend_result = ask_worker(
            config["worker_url"],
            prompt=full_prompt,
            context=context_text,
            model=model,
            timeout=config["request_timeout_seconds"],
            request_id=request_id,
        )
        backend_used, model_used, worker_label = "lan", model, worker_host
    except WorkerError as lan_error:
        _log_failure("lan", model, worker_host, lan_error, round(time.monotonic() - started, 2))

        if not config["local_model"]:
            return (
                f"ERROR: coworker unreachable on LAN worker ({worker_host}): {lan_error}. "
                "No local fallback is configured (set local_model in mcp-server/config.json "
                "to enable one)."
            )

        local_started = time.monotonic()
        try:
            backend_result = ask_local_ollama(
                config["local_ollama_url"],
                model=config["local_model"],
                prompt=full_prompt,
                context=context_text,
                timeout=config["request_timeout_seconds"],
                num_ctx=config["local_num_ctx"],
            )
            backend_used, model_used, worker_label = "local", config["local_model"], "localhost"
        except LocalOllamaError as local_error:
            _log_failure(
                "local", config["local_model"], "localhost", local_error,
                round(time.monotonic() - local_started, 2),
            )
            return (
                f"ERROR: coworker unreachable on LAN worker ({worker_host}): {lan_error}. "
                f"Local fallback ({config['local_model']} on localhost) also failed: {local_error}."
            )

    elapsed = round(time.monotonic() - started, 2)
    telemetry = backend_result.get("telemetry") or {}
    local_prompt_tokens = telemetry.get("prompt_eval_count")
    local_output_tokens = telemetry.get("eval_count")
    local_total_tokens = (
        local_prompt_tokens + local_output_tokens
        if local_prompt_tokens is not None and local_output_tokens is not None
        else None
    )
    response_text = backend_result.get("response", "")

    # Prefer Ollama's REAL token counts for the "local cost" side of the
    # savings estimate; only fall back to a character-based estimate of the
    # response (same RESPONSE_CHARS_PER_TOKEN as the 2026-09-28 benchmark)
    # when Ollama didn't report real counts. tokens_saved_basis says which.
    if local_total_tokens is not None:
        local_cost_tokens = local_total_tokens
        tokens_saved_basis = "measured_local_tokens"
    else:
        local_cost_tokens = round(len(response_text) / RESPONSE_CHARS_PER_TOKEN) if response_text else 0
        tokens_saved_basis = "character_estimate"
    estimated_tokens_saved = estimated_direct_context_tokens - local_cost_tokens

    record["success"] = True
    record["elapsed_seconds"] = elapsed
    record["latency_seconds"] = elapsed
    record["backend"] = backend_used
    record["model"] = model_used
    record["worker"] = worker_label
    record["tokens"] = {
        "local_prompt_tokens": local_prompt_tokens,
        "local_output_tokens": local_output_tokens,
        "local_total_tokens": local_total_tokens,
        "context_tokens_sent_to_local_model": context_tokens_sent_to_local_model,
        "estimated_direct_context_tokens": estimated_direct_context_tokens,
        "estimated_tokens_saved": estimated_tokens_saved,
        "tokens_saved_basis": tokens_saved_basis,
    }
    record["telemetry"] = telemetry
    log_delegation(config["log_path"], record)

    if search_result.paths:
        files_block = "\n".join(
            f"  - {p} ({search_result.reasons.get(p, 'reason unavailable')})"
            for p in search_result.paths
        )
        files_line = f"Files examined:\n{files_block}"
    else:
        files_line = "Files examined: none (no keyword matches -- see warnings)"
    warning_block = "\n".join(f"- {w}" for w in warnings) if warnings else "(none)"

    if not search_result.paths:
        savings_block = "No files were selected, so there is no direct-context baseline to compare against."
    else:
        saved_note = (
            " (negative -- the local response was larger than the estimated direct-read baseline)"
            if estimated_tokens_saved < 0 else ""
        )
        telemetry_lines = (
            [
                f"Local prompt tokens: {local_prompt_tokens:,}",
                f"Local output tokens: {local_output_tokens:,}",
                f"Local total tokens: {local_total_tokens:,}",
            ]
            if local_total_tokens is not None
            else ["Local token telemetry unavailable (Ollama did not return token counts for this call)."]
        )
        gtps = telemetry.get("generation_tokens_per_second")
        if gtps is not None:
            telemetry_lines.append(f"Generation speed: {gtps} tok/s")
        basis_note = "measured local tokens" if tokens_saved_basis == "measured_local_tokens" else "character-based estimate of the response, since Ollama telemetry was unavailable"
        savings_block = "\n".join(telemetry_lines) + (
            f"\nEstimated direct context (if read directly): {estimated_direct_context_tokens:,} tokens (estimate)\n"
            f"Estimated context saved: ~{estimated_tokens_saved:,} tokens{saved_note} "
            f"(estimate using {basis_note}; NOT measured Claude billing tokens)"
        )

    return (
        f"[coworker: backend={backend_used}, model={model_used}, task_type={task_type}, {elapsed}s]\n"
        f"request_id: {request_id}\n"
        f"worker: {worker_label}\n"
        f"{files_line}\n"
        f"Warnings: {warning_block}\n\n"
        f"{savings_block}\n\n"
        f"{response_text}\n\n"
        f"[This is a first-pass analysis from a smaller local model "
        f"({model_used}, backend={backend_used}). Verify anything important "
        "against the actual source before relying on it or reporting it as fact.]"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
