import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from repo_search import (  # noqa: E402
    extract_exact_lookup_candidates,
    extract_keywords,
    find_candidate_files,
    find_exact_matches,
    strip_instructional_text,
)


def test_extract_keywords_dedupes_and_strips_stopwords():
    keywords = extract_keywords("Why does the VPN reconnect sometimes get stuck?")
    assert "vpn" in keywords
    assert "reconnect" in keywords
    assert "the" not in keywords
    assert "does" not in keywords


def test_extract_keywords_combines_multiple_texts_without_duplicates():
    keywords = extract_keywords("vpn reconnect", "vpn input handling")
    assert keywords.count("vpn") == 1
    assert "reconnect" in keywords
    assert "input" in keywords


def test_extract_keywords_drops_short_tokens():
    keywords = extract_keywords("a to of vpn")
    assert keywords == ["vpn"]


@pytest.fixture
def repo_root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    vpn_dir = root / "vpn"
    vpn_dir.mkdir()
    (vpn_dir / "VpnReconnectManager.py").write_text(
        "class VpnReconnectManager:\n    def reconnect(self): ...\n"
    )
    (vpn_dir / "VpnInputHandler.py").write_text(
        "class VpnInputHandler:\n    def handle_input(self): ...\n"
    )
    (root / "unrelated.py").write_text("def totally_unrelated(): pass\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("vpn reconnect")  # should never surface
    return root


def test_finds_files_by_filename_match(repo_root):
    result = find_candidate_files(repo_root, ["reconnect"])
    assert any("VpnReconnectManager.py" in p for p in result.paths)
    assert not any("unrelated.py" in p for p in result.paths)


def test_finds_files_by_content_match_when_filename_doesnt_match(repo_root):
    (repo_root / "misc_helpers.py").write_text("def helper():\n    # handles vpn reconnect logic\n    pass\n")
    result = find_candidate_files(repo_root, ["reconnect"])
    assert any("misc_helpers.py" in p for p in result.paths)


def test_never_surfaces_git_directory(repo_root):
    result = find_candidate_files(repo_root, ["reconnect"])
    assert not any(".git" in p for p in result.paths)


def test_ranks_filename_match_above_content_only_match(repo_root):
    (repo_root / "unrelated_mentions.py").write_text("# reconnect reconnect reconnect reconnect\n")
    result = find_candidate_files(repo_root, ["reconnect"], max_files=1)
    assert "VpnReconnectManager.py" in result.paths[0]


def test_empty_keywords_returns_warning_and_no_paths(repo_root):
    result = find_candidate_files(repo_root, [])
    assert result.paths == []
    assert any("no usable keywords" in w for w in result.warnings)


def test_no_matches_returns_warning(repo_root):
    result = find_candidate_files(repo_root, ["totallynonexistentxyz"])
    assert result.paths == []
    assert any("no files matched" in w for w in result.warnings)


def test_respects_max_files_cap(repo_root):
    for i in range(10):
        (repo_root / f"vpn_extra_{i}.py").write_text("vpn vpn vpn\n")
    result = find_candidate_files(repo_root, ["vpn"], max_files=3)
    assert len(result.paths) == 3


def test_respects_max_scan_files_and_warns(repo_root):
    for i in range(20):
        (repo_root / f"file_{i}.py").write_text("vpn\n")
    result = find_candidate_files(repo_root, ["vpn"], max_scan_files=5)
    assert any("stopped scanning" in w for w in result.warnings)


def test_reasons_are_reported_for_selected_files(repo_root):
    result = find_candidate_files(repo_root, ["reconnect"])
    assert result.paths
    top_path = result.paths[0]
    assert top_path in result.reasons
    assert "reconnect" in result.reasons[top_path].lower()


def test_source_extension_outranks_doc_with_similar_keyword_density(repo_root):
    # A verbose doc that repeats keywords a lot vs. a modestly-sized real
    # source file that matches by filename -- source should win because
    # code-investigation tasks care about source, not prose.
    (repo_root / "ARCHITECTURE.md").write_text(
        "vpn reconnect vpn reconnect vpn reconnect vpn reconnect vpn reconnect. " * 20
    )
    result = find_candidate_files(repo_root, ["vpn", "reconnect"], max_files=1)
    assert "VpnReconnectManager.py" in result.paths[0]


def test_html_is_heavily_deprioritized_against_source(repo_root):
    (repo_root / "index.html").write_text(
        "<html><body>vpn reconnect vpn reconnect vpn reconnect</body></html>" * 20
    )
    result = find_candidate_files(repo_root, ["vpn", "reconnect"], max_files=1)
    assert "VpnReconnectManager.py" in result.paths[0]


def test_tiny_file_repetition_does_not_beat_a_real_filename_match(repo_root):
    # Regression guard for the density-floor bug: a near-empty file that
    # just repeats the keyword must not outscore a genuine filename match.
    (repo_root / "tiny_spam.py").write_text("reconnect " * 50)
    result = find_candidate_files(repo_root, ["reconnect"], max_files=1)
    assert "VpnReconnectManager.py" in result.paths[0]


# --- strip_instructional_text -------------------------------------------


def test_strip_instructional_text_drops_citation_boilerplate():
    task = (
        "Investigate the client <-> server connection reliability problem. "
        "Identify possible causes related to connection lifecycle, heartbeat, "
        "reconnect, network changes, and socket ownership. "
        "Only make claims supported by the provided source; if something is "
        "not shown in the source, say so instead of guessing. "
        "Cite file and function names for every claim."
    )
    stripped = strip_instructional_text(task)
    assert "reliability" in stripped.lower()
    assert "reconnect" in stripped.lower()
    assert "lifecycle" in stripped.lower()
    assert "heartbeat" in stripped.lower()
    # instructional sentences must be gone
    assert "cite" not in stripped.lower()
    assert "claim" not in stripped.lower()
    assert "guessing" not in stripped.lower()
    assert "only make claims" not in stripped.lower()


def test_strip_instructional_text_keeps_descriptive_sentence_with_files_classes():
    # "Identify the relevant files/classes..." is part of the actual ask
    # (WHAT), not an instruction about HOW to answer -- must be kept, this
    # is what retrieval relies on.
    task = (
        "Locate the implementation responsible for VPN input from the client to "
        "the server. Identify the relevant files/classes and explain the actual "
        "data flow. Do not invent components -- only describe what is "
        "actually in the provided source. Cite file and class/function names "
        "for every claim."
    )
    stripped = strip_instructional_text(task)
    assert "files/classes" in stripped or "files" in stripped
    assert "vpn" in stripped.lower()
    assert "do not invent" not in stripped.lower()
    assert "cite" not in stripped.lower()


def test_strip_instructional_text_handles_empty_string():
    assert strip_instructional_text("") == ""


def test_strip_instructional_text_keeps_everything_when_no_instructions_present():
    task = "Explain how the VPN input pipeline works end to end."
    assert strip_instructional_text(task) == task


# --- Regression: answer-format instructions must not pollute retrieval ----


@pytest.fixture
def example_like_repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    android = root / "android" / "app" / "src" / "main" / "java" / "dev" / "example" / "android"
    android.mkdir(parents=True)
    macos = root / "macos" / "Sources" / "ExampleMac"
    macos.mkdir(parents=True)

    # relevant: genuine reconnect/reliability source
    (android / "Reliability.kt").write_text(
        "internal fun reconnectDelayMillis(attempt: Int): Long {\n"
        "    // heartbeat and reconnect backoff logic\n"
        "    return 1000L\n"
        "}\n"
    )
    (android / "SessionManager.kt").write_text(
        "class SessionManager {\n"
        "    fun onSocketConnected() { /* session + connection lifecycle */ }\n"
        "    fun onSocketDisconnected() { /* triggers reconnect */ }\n"
        "}\n"
    )

    # irrelevant: only matches generic instructional words (file/not/claim/source)
    (android / "UploadNotifier.kt").write_text(
        "class UploadNotifier {\n"
        "    fun notify(file: String) { /* shows a notification for a received file */ }\n"
        "}\n"
    )
    (macos / "UploadWindow.swift").write_text(
        "class UploadWindow {\n"
        "    // manages the file transfer progress window, not related to sockets\n"
        "    func showFile() {}\n"
        "}\n"
    )
    (macos / "AlertHistory.swift").write_text(
        "class AlertHistory {\n"
        "    // stores notification history, not a network file\n"
        "    func recordFile() {}\n"
        "}\n"
    )
    return root


def test_regression_reconnect_task_with_instructions_still_finds_real_source(
    example_like_repo,
):
    task = (
        "Investigate the client <-> server connection reliability problem. "
        "Identify possible causes related to connection lifecycle, heartbeat, "
        "reconnect, network changes, and socket ownership. "
        "Only make claims supported by the provided source; if something is "
        "not shown in the source, say so instead of guessing. "
        "Cite file and function names for every claim. "
        "Do not invent components."
    )
    scope = "reconnect heartbeat socket reliability session lifecycle"

    keywords = extract_keywords(scope, strip_instructional_text(task))
    result = find_candidate_files(example_like_repo, keywords, max_files=6)

    assert any("Reliability.kt" in p for p in result.paths), result.paths
    assert any("SessionManager.kt" in p for p in result.paths), result.paths

    reliability_rank = next(i for i, p in enumerate(result.paths) if "Reliability.kt" in p)
    session_rank = next(i for i, p in enumerate(result.paths) if "SessionManager.kt" in p)
    noise_ranks = [
        i for i, p in enumerate(result.paths)
        if "UploadNotifier" in p or "UploadWindow" in p or "AlertHistory" in p
    ]
    for noise_rank in noise_ranks:
        assert reliability_rank < noise_rank
        assert session_rank < noise_rank


def test_regression_fails_without_the_fix_applied(example_like_repo):
    # Demonstrates the bug this fix addresses: WITHOUT stripping
    # instructional text, generic words from the citation boilerplate
    # ("file", "not", "claim") let the irrelevant files outrank the real
    # source. This test intentionally reproduces the pre-fix behavior by
    # extracting keywords from the RAW task text.
    task = (
        "Investigate the client <-> server connection reliability problem. "
        "Only make claims supported by the provided source; if something is "
        "not shown in the source, say so instead of guessing. "
        "Cite file and function names for every claim."
    )
    scope = "reconnect heartbeat socket reliability session lifecycle"

    raw_keywords = extract_keywords(scope, task)  # no strip_instructional_text
    result = find_candidate_files(example_like_repo, raw_keywords, max_files=6)

    # At least one noise file now outranks at least one real file --
    # reproducing the original failure mode.
    ranked = list(result.paths)
    noise_present_above_real = False
    for noise_name in ("UploadNotifier", "UploadWindow", "AlertHistory"):
        noise_idx = next((i for i, p in enumerate(ranked) if noise_name in p), None)
        real_idx = next(
            (i for i, p in enumerate(ranked) if "Reliability.kt" in p or "SessionManager.kt" in p),
            None,
        )
        if noise_idx is not None and (real_idx is None or noise_idx < real_idx):
            noise_present_above_real = True
    assert noise_present_above_real


# --- Exact filename/class lookup -------
#
# Regression coverage for an exact-filename lookup failure: a
# request naming ExampleAccessibilityService.kt selected VpnInputInjector.kt
# instead, because that file mentioned the class name 9x in comments and
# separately matched "vpn"/"input" in its own filename, while the actual
# file's one filename hit scored the same flat FILENAME_MATCH_SCORE as any
# other partial match.


def test_extract_exact_lookup_candidates_finds_filename_with_extension():
    candidates = extract_exact_lookup_candidates(
        "Find and analyze ExampleAccessibilityService.kt. Explain what it does."
    )
    assert ("ExampleAccessibilityService", "kt", None) in candidates


def test_extract_exact_lookup_candidates_finds_bare_identifier():
    candidates = extract_exact_lookup_candidates(
        "Find the ExampleAccessibilityService and explain its role."
    )
    assert ("ExampleAccessibilityService", None, None) in candidates


def test_extract_exact_lookup_candidates_ignores_acronyms_and_plain_words():
    candidates = extract_exact_lookup_candidates(
        "Investigate why VPN reconnect sometimes gets stuck."
    )
    stems = [c[0] for c in candidates]
    assert "VPN" not in stems
    assert "Investigate" not in stems


def test_extract_exact_lookup_candidates_captures_relative_path():
    candidates = extract_exact_lookup_candidates(
        "Look at android/app/src/main/java/dev/example/android/ExampleAccessibilityService.kt"
    )
    matching = [c for c in candidates if c[0] == "ExampleAccessibilityService"]
    assert matching
    assert matching[0][2] is not None  # path hint captured
    assert matching[0][2].endswith("ExampleAccessibilityService")


@pytest.fixture
def exact_lookup_repo(tmp_path):
    """Reproduces the original failure shape: the requested file
    has real content that only weakly matches generic keywords, while an
    unrelated file densely mentions its class name in comments AND matches
    those same generic keywords in its own filename."""
    root = tmp_path / "repo"
    root.mkdir()
    android = root / "android" / "app" / "src" / "main" / "java" / "dev" / "example" / "android"
    android.mkdir(parents=True)
    macos = root / "macos" / "Sources" / "ExampleMac"
    macos.mkdir(parents=True)

    (android / "ExampleAccessibilityService.kt").write_text(
        "class ExampleAccessibilityService : AccessibilityService() {\n"
        "    fun handlePointer() {}\n"
        "}\n"
    )
    (android / "VpnInputInjector.kt").write_text(
        ("// references ExampleAccessibilityService " * 9) +
        "\nclass VpnInputInjector {\n"
        "    // vpn vpn vpn vpn vpn input input input input input\n"
        "    fun handle() {}\n"
        "}\n"
    )
    (macos / "Pairing.swift").write_text(
        "class Pairing {\n    func start() {}\n}\n"
    )
    return root


def test_find_exact_matches_returns_the_requested_file(exact_lookup_repo):
    candidates = extract_exact_lookup_candidates("ExampleAccessibilityService.kt")
    result = find_exact_matches(exact_lookup_repo, candidates)
    assert any("ExampleAccessibilityService.kt" in rel for rel, _ in result.matches)
    assert not result.unresolved


def test_find_exact_matches_works_for_bare_class_name(exact_lookup_repo):
    candidates = extract_exact_lookup_candidates("ExampleAccessibilityService")
    result = find_exact_matches(exact_lookup_repo, candidates)
    assert any("ExampleAccessibilityService.kt" in rel for rel, _ in result.matches)


def test_find_exact_matches_works_for_swift_file(exact_lookup_repo):
    candidates = extract_exact_lookup_candidates("Pairing.swift")
    result = find_exact_matches(exact_lookup_repo, candidates)
    assert any("Pairing.swift" in rel for rel, _ in result.matches)


def test_find_exact_matches_reports_unresolved_for_missing_file(exact_lookup_repo):
    candidates = extract_exact_lookup_candidates("TotallyNonexistentClass.kt")
    result = find_exact_matches(exact_lookup_repo, candidates)
    assert not result.matches
    assert result.unresolved


def test_exact_filename_request_now_selects_the_requested_file_first(exact_lookup_repo):
    # This is the regression itself: previously
    # VpnInputInjector.kt outranked the actual requested file.
    task = "Find and analyze ExampleAccessibilityService.kt. Explain what it does."
    keywords = extract_keywords(strip_instructional_text(task))
    result = find_candidate_files(
        exact_lookup_repo, keywords, exact_lookup_texts=(task,)
    )
    assert result.paths, result.paths
    assert "ExampleAccessibilityService.kt" in result.paths[0]
    assert "exact filename/class match" in result.reasons[result.paths[0]]
    assert not result.unresolved_exact


def test_descriptive_query_still_works_without_exact_lookup_hurting_it(exact_lookup_repo):
    # Exact lookup must be additive, not a regression for the existing
    # descriptive/exploratory path when no exact name is present at all.
    task = "Find the accessibility service that injects pointer input for VPN."
    keywords = extract_keywords(strip_instructional_text(task))
    result = find_candidate_files(
        exact_lookup_repo, keywords, exact_lookup_texts=(task,)
    )
    assert any("ExampleAccessibilityService.kt" in p for p in result.paths)


def test_exact_lookup_is_inert_when_not_requested(exact_lookup_repo):
    # Backward compatibility: omitting exact_lookup_texts must behave
    # exactly like before the fix (pure fuzzy scoring, no exact bias).
    result = find_candidate_files(exact_lookup_repo, ["vpn", "input"])
    assert result.unresolved_exact == []
