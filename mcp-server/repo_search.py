"""Minimal, unindexed repository search.

This is grep-shaped keyword search: filename substring matches score
highest, content substring matches score lower and are normalized by file
size (density, not raw count) so a long, keyword-repetitive prose file can't
out-score a short, precisely-named source file just by being long. An
extension weight further biases ranking toward actual source code
(.kt/.swift/...) and away from documentation (.md) and markup (.html) for
code-investigation tasks. No ranking model, no index, nothing persisted
between calls. It exists so `delegate_to_coworker` can go from a loose
`scope`/`task` description straight to candidate files, without first
requiring Claude to already know exact paths -- if Claude had to enumerate
paths itself first, it would have already done the exploration the worker
was supposed to save it from.

If this proves too slow or too imprecise, the next step is an index, not
more ranking heuristics here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from context_builder import SKIP_DIR_NAMES, SKIP_EXTENSIONS, is_sensitive_file

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "are",
    "why", "what", "how", "this", "that", "it", "does", "do", "with", "from",
    "when", "where", "which", "be", "been", "was", "were", "at", "as", "by",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

# Sentence-level markers for instructional/answer-format boilerplate --
# "how to answer" rather than "what to investigate". A real delegation task
# routinely includes citation/anti-hallucination instructions, and tokenizing those verbatim pollutes search with
# generic words ("cite", "file", "claim", "only", "not"...) that outweigh
# the actual domain terms by sheer filename-match luck. This is a short, principled list of
# whole-sentence markers -- not a word-level stopword list -- so it drops
# entire instructional sentences without touching domain words that happen
# to appear in a legitimate descriptive sentence.
_INSTRUCTION_SENTENCE_MARKERS = (
    "cite ",
    "do not invent",
    "do not assume",
    "do not guess",
    "only make claims",
    "distinguish fact",
    "distinguish between fact",
    "say so instead of guessing",
    "flag anything",
    "if something is not shown",
    "if the source does not",
    "verify anything",
    "verify your",
    "be concise",
    "be concrete",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

FILENAME_MATCH_SCORE = 5

# Per-keyword cap on raw content-match count, so a file that happens to
# repeat one keyword dozens of times doesn't dominate purely on repetition.
CONTENT_MATCH_CAP_PER_KEYWORD = 20

# Content score = (capped raw matches / file size in KB) * this scale, i.e.
# match density rather than raw frequency -- a 2KB file mentioning "vpn"
# 5 times should outrank a 40KB file mentioning it 5 times too.
CONTENT_DENSITY_SCALE = 2.0

# Biases ranking toward real source over docs/markup for code-investigation
# tasks. Not exclusion -- a doc can still win if nothing else matches at all.
EXTENSION_WEIGHTS: dict[str, float] = {
    # native/application source
    ".kt": 3.0, ".swift": 3.0, ".java": 3.0, ".m": 3.0, ".mm": 3.0,
    ".h": 3.0, ".hpp": 3.0, ".c": 3.0, ".cc": 3.0, ".cpp": 3.0,
    ".py": 3.0, ".js": 3.0, ".ts": 3.0, ".go": 3.0, ".rs": 3.0, ".rb": 3.0,
    # config/build -- neutral, sometimes genuinely relevant (manifests, etc.)
    ".gradle": 1.0, ".json": 1.0, ".yml": 1.0, ".yaml": 1.0,
    ".xml": 1.0, ".toml": 1.0, ".kts": 1.0,
    # documentation -- real signal sometimes, but should lose to source code
    ".md": 0.3, ".txt": 0.3, ".rst": 0.3,
    # markup/web -- almost never relevant to native code investigation
    ".html": 0.1, ".htm": 0.1,
}
DEFAULT_EXTENSION_WEIGHT = 1.0


@dataclass
class RepoSearchResult:
    paths: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    keywords_used: list[str] = field(default_factory=list)
    # path -> human-readable reason it was selected (filename/content hits,
    # extension weight applied), for "why was this file chosen" reporting.
    reasons: dict[str, str] = field(default_factory=dict)
    # Exact-lookup candidates (filenames/class names named explicitly in the
    # task/scope text) for which NO file was found -- surfaced so the caller
    # can warn Claude/the worker not to attribute some OTHER selected file's
    # content to a name that was actually never located. See
    # find_exact_matches below.
    unresolved_exact: list[str] = field(default_factory=list)


# --- Exact filename/class lookup ------------------------------------------
#
# The fuzzy scorer above is deliberately approximate density scoring -- fine
# for descriptive/exploratory tasks, but it treats "the task text names this
# exact file" as just one more keyword hit worth a flat FILENAME_MATCH_SCORE,
# identical in weight to any other partial word match. That let a file which
# merely MENTIONS a class name in comments (and separately matches a couple
# of generic words in ITS OWN filename) outscore the actual file being asked
# for: a request for "ExampleAccessibilityService.kt"
# selected VpnInputInjector.kt (which references that class name 9 times in
# comments, and whose own filename matches unrelated keywords "vpn"/"input")
# instead of the requested file itself. This section adds a literal,
# closed-form filename/stem lookup tried BEFORE fuzzy scoring -- exact
# matches always rank first and are never crowded out by content density.
# It does NOT replace the fuzzy scorer, which still fills any remaining
# candidate-file slots.

_CODE_EXTENSIONS = (
    "kt", "swift", "java", "py", "js", "jsx", "ts", "tsx", "go", "rs", "rb",
    "m", "mm", "h", "hpp", "c", "cc", "cpp", "gradle", "kts", "xml", "json",
    "yml", "yaml", "md",
)

# Matches a filename (optionally preceded by relative path segments) with a
# known source/config extension, e.g. "ExampleAccessibilityService.kt" or
# "android/.../ExampleAccessibilityService.kt". Named groups:
#   path = the whole matched span including any leading path segments
#   stem = just the final filename component, extension stripped
#   ext  = the extension, lowercase
_PATH_LIKE_RE = re.compile(
    r"(?P<path>(?:[\w-]+/)*(?P<stem>[\w-]+))\.(?P<ext>" + "|".join(_CODE_EXTENSIONS) + r")\b",
    re.IGNORECASE,
)

# A bare PascalCase/camelCase identifier with no extension, e.g. a class
# name ("ExampleAccessibilityService") mentioned without its filename.
# Requires at least two internal upper-then-lower "humps" so a single
# capitalized English word ("Investigate", "Only") never qualifies, and an
# all-caps acronym ("VPN") never qualifies either (no lowercase run right
# after the leading capital).
_IDENTIFIER_RE = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*){1,}\b")

# Minimum candidate length for exact lookup -- short stems ("io", "ui") are
# too likely to accidentally exact-match an unrelated file.
_MIN_EXACT_CANDIDATE_LEN = 4


def extract_exact_lookup_candidates(*texts: str) -> list[tuple[str, str | None, str]]:
    """Pull filename/path- or class-name-shaped tokens straight out of RAW
    task/scope text (not the lowercased/stopword-filtered fuzzy keyword
    list -- case and the literal extension are exactly the signal used
    here). Returns (stem, ext_or_None, path_or_None) triples: `path` is the
    fuller relative-path text when the mention included one (e.g.
    "android/.../Foo.kt"), else None; `ext` is the named extension, or None
    for a bare identifier mention.
    """
    seen: dict[tuple[str, str | None, str | None], None] = {}
    for text in texts:
        if not text:
            continue
        for m in _PATH_LIKE_RE.finditer(text):
            stem = m.group("stem")
            ext = m.group("ext").lower()
            path = m.group("path")
            path = path if "/" in path else None
            seen.setdefault((stem, ext, path), None)
        for m in _IDENTIFIER_RE.finditer(text):
            seen.setdefault((m.group(0), None, None), None)
    return list(seen.keys())


@dataclass
class ExactMatchResult:
    matches: list[tuple[str, str]] = field(default_factory=list)  # (rel_path, reason)
    unresolved: list[str] = field(default_factory=list)


def find_exact_matches(
    repo_root: Path,
    candidates: list[tuple[str, str | None, str | None]],
    max_scan_files: int = 5000,
) -> ExactMatchResult:
    """Literal filename/stem/path lookup, tried BEFORE fuzzy scoring.

    For each (stem, ext, path) candidate:
      - if `path` was given (the mention included slashes), prefer a file
        whose relative path ends with that path, case-insensitively;
      - else if `ext` was given, prefer a file whose stem AND extension
        both match exactly;
      - else match on stem alone, any extension (covers "class name with no
        filename mentioned" and serves as the fallback when an ext was
        given but nothing with that exact extension exists).

    This is a small, closed set of exact-equality rules -- not a second
    fuzzy scorer -- so "exact" keeps meaning exact.
    """
    candidates = [c for c in candidates if len(c[0]) >= _MIN_EXACT_CANDIDATE_LEN]
    if not candidates:
        return ExactMatchResult()

    by_stem: dict[str, list[tuple[str, str]]] = {}  # stem_lower -> [(rel, ext_lower)]
    scanned = 0
    for path in repo_root.rglob("*"):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if is_sensitive_file(path):
            continue
        scanned += 1
        if scanned > max_scan_files:
            break
        rel = str(path.relative_to(repo_root))
        by_stem.setdefault(path.stem.lower(), []).append((rel, path.suffix.lstrip(".").lower()))

    matches: list[tuple[str, str]] = []
    matched_rels: set[str] = set()
    unresolved: list[str] = []

    for stem, ext, rel_path_hint in candidates:
        stem_lower = stem.lower()
        candidates_for_stem = by_stem.get(stem_lower, [])
        display = f"{rel_path_hint}" if rel_path_hint else (f"{stem}.{ext}" if ext else stem)

        resolved: list[str] = []
        if rel_path_hint:
            hint_lower = rel_path_hint.lower()
            resolved = [rel for rel, _ in candidates_for_stem if rel.lower().endswith(hint_lower)]
        if not resolved and ext:
            resolved = [rel for rel, file_ext in candidates_for_stem if file_ext == ext]
        if not resolved:
            resolved = [rel for rel, _ in candidates_for_stem]

        if not resolved:
            unresolved.append(display)
            continue

        for rel in resolved:
            if rel in matched_rels:
                continue
            matched_rels.add(rel)
            matches.append((rel, f"exact filename/class match: {display}"))

    return ExactMatchResult(matches=matches, unresolved=unresolved)


def strip_instructional_text(text: str) -> str:
    """Drop sentences describing HOW to answer (citation/anti-hallucination
    boilerplate), keeping only sentences describing WHAT to investigate.

    Search keyword extraction should run on the result of this, not on raw
    task text -- see the comment above
    _INSTRUCTION_SENTENCE_MARKERS for why. Retrieval-independent from model prompting: this has
    no knowledge of task_type or the server's prompt templates, it just
    recognizes the linguistic shape of an instructional sentence.
    """
    if not text:
        return ""
    sentences = _SENTENCE_SPLIT_RE.split(text)
    kept = [
        s for s in sentences
        if s.strip() and not any(marker in s.lower() for marker in _INSTRUCTION_SENTENCE_MARKERS)
    ]
    return " ".join(kept)


def extract_keywords(*texts: str, min_len: int = 3) -> list[str]:
    """Tokenize and dedupe keywords from one or more free-text strings."""
    seen: dict[str, None] = {}
    for text in texts:
        if not text:
            continue
        for match in _TOKEN_RE.findall(text.lower()):
            if len(match) < min_len or match in _STOPWORDS:
                continue
            seen.setdefault(match, None)
    return list(seen.keys())


def _extension_weight(path: Path) -> float:
    return EXTENSION_WEIGHTS.get(path.suffix.lower(), DEFAULT_EXTENSION_WEIGHT)


def _score_file(rel: str, content: str | None, keywords: list[str]) -> tuple[float, str]:
    """Returns (score, reason). Reason is human-readable for reporting."""
    name_lower = rel.lower()
    filename_hits = [kw for kw in keywords if kw in name_lower]
    filename_score = FILENAME_MATCH_SCORE * len(filename_hits)

    content_score = 0.0
    content_hits: list[str] = []
    if content:
        content_lower = content.lower()
        # Floor at 1KB so a tiny file that happens to repeat a keyword a
        # few times doesn't get an inflated density score just for being
        # small -- without this, a 100-byte file mentioning a keyword 3
        # times can outscore a legitimately relevant multi-KB source file.
        size_kb = max(len(content) / 1000.0, 1.0)
        raw_total = 0
        for kw in keywords:
            count = min(content_lower.count(kw), CONTENT_MATCH_CAP_PER_KEYWORD)
            if count > 0:
                content_hits.append(f"{kw}x{count}")
                raw_total += count
        if raw_total > 0:
            content_score = (raw_total / size_kb) * CONTENT_DENSITY_SCALE
            # Clamp so pure content repetition (a tiny file spamming one
            # keyword, or a verbose doc repeating several) can never
            # heavily outweigh an actual filename/identifier match -- it
            # can only ever be worth ~1.5 filename matches.
            content_score = min(content_score, FILENAME_MATCH_SCORE * 1.5)

    base_score = filename_score + content_score
    weight = EXTENSION_WEIGHTS.get(Path(rel).suffix.lower(), DEFAULT_EXTENSION_WEIGHT)
    final_score = base_score * weight

    reason_parts = []
    if filename_hits:
        reason_parts.append(f"filename match: {', '.join(filename_hits)}")
    if content_hits:
        reason_parts.append(f"content density match: {', '.join(content_hits)}")
    reason_parts.append(f"extension weight: {weight}x")
    reason = "; ".join(reason_parts)

    return final_score, reason


def find_candidate_files(
    repo_root: Path,
    keywords: list[str],
    max_files: int = 6,
    max_scan_files: int = 5000,
    max_file_read_bytes: int = 300_000,
    exact_lookup_texts: tuple[str, ...] = (),
) -> RepoSearchResult:
    warnings: list[str] = []

    exact_candidates = extract_exact_lookup_candidates(*exact_lookup_texts)
    exact_result = (
        find_exact_matches(repo_root, exact_candidates, max_scan_files=max_scan_files)
        if exact_candidates
        else ExactMatchResult()
    )
    exact_paths = [rel for rel, _ in exact_result.matches][:max_files]
    reasons: dict[str, str] = {
        rel: reason for rel, reason in exact_result.matches if rel in exact_paths
    }
    remaining_slots = max(0, max_files - len(exact_paths))

    if not keywords:
        if not exact_paths:
            warnings.append("no usable keywords extracted from task/scope")
            return RepoSearchResult(warnings=warnings, unresolved_exact=exact_result.unresolved)
        return RepoSearchResult(
            paths=exact_paths, reasons=reasons, unresolved_exact=exact_result.unresolved
        )

    scored: list[tuple[float, str, str]] = []  # (score, rel_path, reason)
    scanned = 0
    truncated_scan = False

    for path in repo_root.rglob("*"):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if is_sensitive_file(path):
            continue

        scanned += 1
        if scanned > max_scan_files:
            truncated_scan = True
            break

        rel = str(path.relative_to(repo_root))

        content: str | None = None
        try:
            if path.stat().st_size <= max_file_read_bytes:
                content = path.read_text(errors="ignore")
        except OSError:
            continue

        score, reason = _score_file(rel, content, keywords)
        if score > 0:
            scored.append((score, rel, reason))

    if truncated_scan:
        warnings.append(
            f"stopped scanning after {max_scan_files} files; results may be incomplete "
            "(large repository: raise max_scan_files or narrow the scope)"
        )

    scored.sort(key=lambda triple: -triple[0])
    fuzzy_ranked = [(score, rel, reason) for score, rel, reason in scored if rel not in exact_paths]
    fuzzy_top = fuzzy_ranked[:remaining_slots]

    top_paths = exact_paths + [rel for _, rel, _ in fuzzy_top]
    for _, rel, reason in fuzzy_top:
        reasons[rel] = reason

    if not top_paths:
        warnings.append(f"no files matched keywords: {keywords}")

    return RepoSearchResult(
        paths=top_paths,
        warnings=warnings,
        keywords_used=keywords,
        reasons=reasons,
        unresolved_exact=exact_result.unresolved,
    )
