"""SEARCH/REPLACE, unified-diff, JSON, and code-fence parsing and anchoring helpers."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re

from app.ai.apply_patch import paths_refer_to_same_file
from app.ai.manuscript_context import _code_portion

_SEARCH_REPLACE_RE = re.compile(
    r"^[ \t]*<{3,}[ \t]*SEARCH\b[^\n]*\r?\n(.*?)\r?\n[ \t]*={3,}[ \t]*\r?\n(?:(.*?)\r?\n)?[ \t]*>{3,}[ \t]*REPLACE\b[^\n]*",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)

_SR_START_RE = re.compile(
    r"^[ \t]*<{3,}[ \t]*SEARCH(?:\b[ \t]*(.*))?$",
    re.IGNORECASE,
)
_SR_DIV_RE = re.compile(r"^[ \t]*={3,}[ \t]*$")
_SR_END_RE = re.compile(r"^[ \t]*>{3,}[ \t]*REPLACE\b[^\n]*$", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*```[\w+-]*[ \t]*$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]*```[ \t]*$")
_FENCE_SCAN_OPEN_RE = re.compile(r"^[ \t]*(`{3,})[ \t]*([A-Za-z0-9_+-]*)(?:[ \t]+[^`]*)?$")
_FENCE_SCAN_CLOSE_RE = re.compile(r"^[ \t]*(`{3,})[ \t]*$")
_LINE_TAG_RE = re.compile(r":\d+(?:-\d+)?$")
_FUZZY_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

_ELLIPSIS_LINE_RE = re.compile(r"^(?:%\s*)?(?:\.{3,}|…)\s*$")
_BEGIN_ENV_RE = re.compile(r"^\\begin\{([A-Za-z0-9_*]+)\}")
_END_ENV_RE = re.compile(r"^\\end\{([A-Za-z0-9_*]+)\}")
_ENV_ANY_RE = re.compile(r"\\(?P<kind>begin|end)\{(?P<env>[A-Za-z0-9_*]+)\}")

_UNIFIED_HUNK_HDR_RE = re.compile(
    r"^@@\s*-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@"
)

_FUZZY_MIN_RATIO = 0.85
_FUZZY_SINGLE_LINE_MIN_RATIO = 0.88
_FUZZY_AMBIGUITY_MARGIN = 0.04
_FUZZY_SINGLE_LINE_MIN_CHARS = 20
_FUZZY_TOKEN_OVERLAP_MIN = 0.45
_FUZZY_BREAK_MISMATCH_PENALTY = 0.05

_ELLIPSIS_MIN_GAP_LINES = 80
_ELLIPSIS_GAP_MULTIPLIER = 8

_CODE_FENCE_MIN_RATIO = 0.45
_CODE_FENCE_AMBIGUITY_MARGIN = 0.05


@dataclass(frozen=True)
class SearchReplaceBlock:
    """One parsed SEARCH/REPLACE block from a model response."""

    search_text: str
    replace_text: str
    path_hint: str | None = None


@dataclass(frozen=True)
class UnifiedDiffHunk:
    """One parsed hunk from a fenced unified diff block."""

    original_text: str
    replacement_text: str
    line_hint: int | None = None
    path_hint: str | None = None
    orig_line_count: int | None = None
    repl_line_count: int | None = None


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _detect_eol(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _extract_path_hint(raw_hint: str | None) -> str | None:
    if not raw_hint:
        return None
    cleaned = raw_hint.strip().strip("`'\":()[]").strip()
    cleaned = _LINE_TAG_RE.sub("", cleaned).strip("`'\":()[]").strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    if "/" in cleaned or "\\" in cleaned or "." in cleaned:
        return cleaned
    return None


@dataclass
class _SRParserState:
    """Mutable parser state for line-based SEARCH/REPLACE block extraction."""

    state: str = "outside"
    buf_raw: list[str] = field(default_factory=list)
    search_lines: list[str] = field(default_factory=list)
    replace_lines: list[str] = field(default_factory=list)
    out_lines: list[str] = field(default_factory=list)
    blocks: list[SearchReplaceBlock] = field(default_factory=list)
    path_hint: str | None = None
    fence_idx: int | None = None
    incomplete_count: int = 0

    def reset(self) -> None:
        self.state = "outside"
        self.buf_raw = []
        self.search_lines = []
        self.replace_lines = []
        self.path_hint = None
        self.fence_idx = None

    def discard_opening_fence(self) -> None:
        if self.fence_idx is not None and self.fence_idx == len(self.out_lines) - 1:
            self.out_lines.pop()
        self.fence_idx = None

    def begin_search(
        self, line: str, match: re.Match[str], *, check_fence: bool
    ) -> None:
        if check_fence:
            self.fence_idx = (
                len(self.out_lines) - 1
                if self.out_lines and _FENCE_OPEN_RE.match(self.out_lines[-1])
                else None
            )
        self.state = "search"
        self.path_hint = _extract_path_hint(match.group(1))
        self.buf_raw = [line]
        self.search_lines = []
        self.replace_lines = []

    def step_outside(self, line: str, start_m: re.Match[str] | None) -> None:
        if start_m is not None:
            self.begin_search(line, start_m, check_fence=True)
        elif _SR_END_RE.match(line):
            self.incomplete_count += 1
        else:
            self.out_lines.append(line)

    def step_search(self, line: str, start_m: re.Match[str] | None) -> None:
        if _SR_DIV_RE.match(line):
            self.state = "replace"
            self.buf_raw.append(line)
            return
        if start_m is not None:
            self.incomplete_count += 1
            self.discard_opening_fence()
            self.begin_search(line, start_m, check_fence=False)
            return
        if _SR_END_RE.match(line) or (self.fence_idx is not None and _FENCE_CLOSE_RE.match(line)):
            self.incomplete_count += 1
            self.discard_opening_fence()
            self.reset()
            return
        if self.fence_idx is None and _FENCE_OPEN_RE.match(line):
            self.incomplete_count += 1
            self.reset()
            self.out_lines.append(line)
            return
        self.buf_raw.append(line)
        self.search_lines.append(line)

    def step_replace(self, line: str, start_m: re.Match[str] | None) -> None:
        if _SR_END_RE.match(line):
            self.buf_raw.append(line)
            self.blocks.append(
                SearchReplaceBlock(
                    search_text="\n".join(self.search_lines),
                    replace_text="\n".join(self.replace_lines),
                    path_hint=self.path_hint,
                )
            )
            self.out_lines.extend(self.buf_raw)
            self.reset()
            return
        if start_m is not None:
            self.incomplete_count += 1
            self.discard_opening_fence()
            self.begin_search(line, start_m, check_fence=False)
            return
        if self.fence_idx is not None and _FENCE_CLOSE_RE.match(line):
            self.incomplete_count += 1
            self.discard_opening_fence()
            self.reset()
            return
        self.buf_raw.append(line)
        self.replace_lines.append(line)

    def step(self, line: str) -> None:
        start_m = _SR_START_RE.match(line)
        if self.state == "outside":
            self.step_outside(line, start_m)
        elif self.state == "search":
            self.step_search(line, start_m)
        else:
            self.step_replace(line, start_m)

    def finish(self) -> None:
        if self.state != "outside":
            self.incomplete_count += 1
            self.discard_opening_fence()


def parse_search_replace_and_clean(
    text: str,
) -> tuple[list[SearchReplaceBlock], str, int]:
    """Parse complete SEARCH/REPLACE blocks and strip malformed/unclosed blocks safely."""
    lines = _normalize_newlines(text).split("\n")
    parser = _SRParserState()
    for line in lines:
        parser.step(line)
    parser.finish()

    if parser.incomplete_count == 0:
        return parser.blocks, text, 0
    cleaned = "\n".join(parser.out_lines).rstrip()
    return parser.blocks, cleaned, parser.incomplete_count


def parse_search_replace_blocks(text: str) -> list[SearchReplaceBlock]:
    """Extract all well-formed SEARCH/REPLACE blocks using line-based parsing."""
    blocks, _, _ = parse_search_replace_and_clean(text)
    return blocks


def _strip_incomplete_edit_blocks(text: str) -> tuple[str, int]:
    """Remove unclosed/malformed SEARCH/REPLACE blocks while preserving valid ones and prose."""
    _, cleaned, incomplete_count = parse_search_replace_and_clean(text)
    return cleaned, incomplete_count


def extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Scan markdown fenced code blocks at line starts, returning (lang, body) pairs."""
    blocks: list[tuple[str, str]] = []
    open_len = 0
    open_lang = ""
    buf: list[str] = []
    in_fence = False

    for line in _normalize_newlines(text).split("\n"):
        if not in_fence:
            open_m = _FENCE_SCAN_OPEN_RE.match(line)
            if open_m is not None:
                open_len = len(open_m.group(1))
                open_lang = (open_m.group(2) or "").strip().lower()
                buf = []
                in_fence = True
            continue
        close_m = _FENCE_SCAN_CLOSE_RE.match(line)
        if close_m is not None and len(close_m.group(1)) >= open_len:
            blocks.append((open_lang, "\n".join(buf)))
            in_fence = False
            open_len = 0
            open_lang = ""
            buf = []
        else:
            buf.append(line)
    return blocks


def extract_code_fences(text: str) -> list[str]:
    """Return bodies of fenced ```latex, ```tex, or bare ``` code blocks."""
    return [
        body
        for lang, body in extract_fenced_blocks(text)
        if lang in {"", "latex", "tex"}
    ]


def extract_json_fences(text: str) -> list[str]:
    """Return bodies of fenced ```json blocks."""
    return [
        body
        for lang, body in extract_fenced_blocks(text)
        if lang == "json"
    ]


def _looks_like_unified_diff(body: str) -> bool:
    lines = _normalize_newlines(body).splitlines()
    return any(_UNIFIED_HUNK_HDR_RE.match(line) for line in lines)


def extract_unified_diff_bodies(text: str) -> list[str]:
    """Return fenced unified diff bodies that parse to at least one hunk."""
    bodies: list[str] = []
    for lang, body in extract_fenced_blocks(text):
        if lang not in {"diff", "patch", ""}:
            continue
        if lang == "" and not _looks_like_unified_diff(body):
            continue
        if _parse_unified_diff_hunks_with_hints(body):
            bodies.append(body)
    return bodies


def has_any_edit_format(text: str) -> bool:
    """Return True when `text` contains any supported edit representation."""
    blocks, cleaned, _ = parse_search_replace_and_clean(text)
    if blocks:
        return True
    if extract_json_fences(cleaned):
        return True
    if extract_unified_diff_bodies(cleaned):
        return True
    if extract_code_fences(cleaned):
        return True
    return False


def _is_invalid_window(w_start: int, w_end: int, total_lines: int) -> bool:
    return w_end < 1 or w_start > total_lines or w_end < w_start


def _resolve_search_windows(
    total_lines: int,
    *,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Return clamped 1-based inclusive windows; empty list means no lines are searchable."""
    if total_lines <= 0:
        return []
    if search_windows is not None:
        if not search_windows:
            return []
        raw_windows = search_windows
    elif window is not None:
        raw_windows = [window]
    else:
        return [(1, total_lines)]

    clamped: list[tuple[int, int]] = []
    for w_start, w_end in raw_windows:
        if _is_invalid_window(w_start, w_end, total_lines):
            continue
        first = max(1, min(total_lines, w_start))
        last = max(first, min(total_lines, w_end))
        clamped.append((first, last))
    if not clamped:
        return []
    ordered = sorted(clamped)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _overlaps_any(
    start_line: int,
    end_line: int,
    exclude_spans: list[tuple[int, int]] | None,
) -> bool:
    if not exclude_spans:
        return False
    return any(cs <= end_line and start_line <= ce for cs, ce in exclude_spans)


def _pick_best_span(
    matches: list[tuple[int, int, int]],
    prefer_line: int | None,
) -> tuple[int, int]:
    """Choose the best (start, end) from (start, end, window_index) candidates."""
    if prefer_line is None:
        best = min(matches, key=lambda item: (-item[2], item[0]))
        return best[0], best[1]

    def distance(item: tuple[int, int, int]) -> tuple[int, int, int]:
        span_start, span_end, window_idx = item
        if span_start <= prefer_line <= span_end:
            dist = 0
        else:
            dist = min(abs(prefer_line - span_start), abs(prefer_line - span_end))
        return (dist, -window_idx, span_start)

    best = min(matches, key=distance)
    return best[0], best[1]


def _locate_line_span(
    full_text: str,
    snippet: str,
    *,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
    prefer_line: int | None = None,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Locate snippet as whole lines. A leading blank line must be a blank line in the file.

    When several copies sit in the window(s), the one closest to prefer_line wins,
    breaking ties in favor of the most recently read window.
    """
    norm_snippet = _normalize_newlines(snippet)
    if not norm_snippet or not norm_snippet.strip("\n"):
        return None
    lines = _normalize_newlines(full_text).splitlines()
    windows = _resolve_search_windows(
        len(lines), window=window, search_windows=search_windows
    )
    if not windows:
        return None
    wanted = norm_snippet.split("\n")
    width = len(wanted)
    matches: list[tuple[int, int, int]] = []
    for window_idx, (start, end) in enumerate(windows):
        last_start = end - width + 1
        for line_no in range(start, last_start + 1):
            span_end = line_no + width - 1
            if _overlaps_any(line_no, span_end, exclude_spans):
                continue
            if lines[line_no - 1 : line_no - 1 + width] == wanted:
                matches.append((line_no, span_end, window_idx))
    if not matches:
        return None
    return _pick_best_span(matches, prefer_line)


def _normalize_ws(line: str) -> str:
    """Collapse internal whitespace runs and strip edges."""
    return " ".join(line.split())


def _nonempty_norm_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based line_no, normalized_text) for every non-blank line."""
    return [
        (idx + 1, norm)
        for idx, line in enumerate(lines)
        if (norm := _normalize_ws(line))
    ]


def _norm_lines_with_breaks(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based line_no, normalized_text_or_empty) preserving paragraph breaks.

    Leading and trailing blank lines are omitted (handled by boundary flags), and
    consecutive internal blank lines collapse to a single `""` separator entry.
    """
    raw = [(idx + 1, _normalize_ws(line)) for idx, line in enumerate(lines)]
    first_nonempty = next((i for i, (_, text) in enumerate(raw) if text), None)
    if first_nonempty is None:
        return []
    last_nonempty = next(i for i in range(len(raw) - 1, -1, -1) if raw[i][1])
    collapsed: list[tuple[int, str]] = []
    for line_no, text in raw[first_nonempty : last_nonempty + 1]:
        if text == "":
            if collapsed and collapsed[-1][1] != "":
                collapsed.append((line_no, ""))
        else:
            collapsed.append((line_no, text))
    return collapsed


def _locate_normalized_span(
    file_lines: list[str],
    snippet_lines: list[str],
    windows: list[tuple[int, int]],
    prefer_line: int | None,
    *,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Match normalized lines while preserving internal blank-line paragraph boundaries."""
    file_entries = _norm_lines_with_breaks(file_lines)
    wanted_entries = [text for _, text in _norm_lines_with_breaks(snippet_lines)]
    if not wanted_entries or len(file_entries) < len(wanted_entries):
        return None
    require_leading_blank = not snippet_lines[0].strip()
    require_trailing_blank = not snippet_lines[-1].strip()
    count = len(wanted_entries)
    matches: list[tuple[int, int, int]] = []
    for idx in range(len(file_entries) - count + 1):
        if [entry[1] for entry in file_entries[idx : idx + count]] != wanted_entries:
            continue
        span_start = file_entries[idx][0]
        span_end = file_entries[idx + count - 1][0]
        if require_leading_blank:
            if span_start <= 1 or file_lines[span_start - 2].strip():
                continue
            span_start -= 1
        if require_trailing_blank:
            if span_end >= len(file_lines) or file_lines[span_end].strip():
                continue
            span_end += 1
        if _overlaps_any(span_start, span_end, exclude_spans):
            continue
        for window_idx, (w_s, w_e) in enumerate(windows):
            if w_s <= span_start and span_end <= w_e:
                matches.append((span_start, span_end, window_idx))
                break
    if not matches:
        return None
    return _pick_best_span(matches, prefer_line)


def _advance_env_stack(stack: list[str], line_text: str) -> bool:
    """Update LaTeX environment stack for one code line; return False on underflow."""
    code = _code_portion(line_text)
    for m in _ENV_ANY_RE.finditer(code):
        kind = m.group("kind")
        env = m.group("env")
        if kind == "begin":
            stack.append(env)
        elif stack and stack[-1] == env:
            stack.pop()
        elif env in stack:
            while stack and stack[-1] != env:
                stack.pop()
            if stack:
                stack.pop()
        else:
            return False
    return True


def _find_ellipsis_match_end(
    nonempty_file: list[tuple[int, str]],
    p_idx: int,
    p_len: int,
    suffix: list[str],
    max_gap: int,
    require_balanced: bool,
) -> int | None:
    """Find the matching suffix line for an ellipsis prefix starting at `p_idx`."""
    span_start = nonempty_file[p_idx][0]
    stack: list[str] = []
    for idx in range(p_idx, p_idx + p_len):
        if not _advance_env_stack(stack, nonempty_file[idx][1]):
            stack.clear()
    cursor_idx = p_idx + p_len
    s_len = len(suffix)
    for s_idx in range(p_idx + p_len, len(nonempty_file) - s_len + 1):
        while cursor_idx < s_idx:
            if not _advance_env_stack(stack, nonempty_file[cursor_idx][1]):
                return None
            cursor_idx += 1
        span_end = nonempty_file[s_idx + s_len - 1][0]
        if span_end - span_start > max_gap:
            return None
        if [e[1] for e in nonempty_file[s_idx : s_idx + s_len]] != suffix:
            continue
        if require_balanced:
            check_stack = list(stack)
            if not all(_advance_env_stack(check_stack, nonempty_file[idx][1]) for idx in range(s_idx, s_idx + s_len)):
                continue
            if check_stack:
                continue
        return span_end
    return None


def _locate_ellipsis_span(
    nonempty_file: list[tuple[int, str]],
    snippet_lines: list[str],
    windows: list[tuple[int, int]],
    prefer_line: int | None,
    *,
    repl: str | None = None,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Anchor a SEARCH snippet containing a single '...' / '% ...' ellipsis line."""
    if repl is not None and any(_ELLIPSIS_LINE_RE.match(l.strip()) for l in repl.splitlines()):
        return None

    ellipsis_indices = [
        i for i, line in enumerate(snippet_lines) if _ELLIPSIS_LINE_RE.match(line.strip())
    ]
    if len(ellipsis_indices) != 1:
        return None
    split_at = ellipsis_indices[0]
    prefix = [_normalize_ws(l) for l in snippet_lines[:split_at] if l.strip()]
    suffix = [_normalize_ws(l) for l in snippet_lines[split_at + 1 :] if l.strip()]
    if not prefix or not suffix:
        return None

    prefix_stack: list[str] = []
    for p_line in prefix:
        if not _advance_env_stack(prefix_stack, p_line):
            prefix_stack.clear()
    require_balanced = bool(prefix_stack)
    max_gap = max(_ELLIPSIS_MIN_GAP_LINES, len(snippet_lines) * _ELLIPSIS_GAP_MULTIPLIER)
    p_len, s_len = len(prefix), len(suffix)
    candidates: list[tuple[int, int, int]] = []
    for p_idx in range(len(nonempty_file) - p_len - s_len + 1):
        if [e[1] for e in nonempty_file[p_idx : p_idx + p_len]] != prefix:
            continue
        span_start = nonempty_file[p_idx][0]
        span_end = _find_ellipsis_match_end(
            nonempty_file, p_idx, p_len, suffix, max_gap, require_balanced
        )
        if span_end is None or _overlaps_any(span_start, span_end, exclude_spans):
            continue
        for window_idx, (w_s, w_e) in enumerate(windows):
            if w_s <= span_start and span_end <= w_e:
                candidates.append((span_start, span_end, window_idx))
                break
    if not candidates or (len(candidates) > 1 and prefer_line is None):
        return None
    return _pick_best_span(candidates, prefer_line)


def _fuzzy_tokens(text: str) -> set[str]:
    return set(_FUZZY_TOKEN_RE.findall(text))


def _passes_token_overlap_prefilter(
    wanted_tokens: set[str], cand_tokens: set[str]
) -> bool:
    if not wanted_tokens or not cand_tokens:
        return False
    overlap = len(wanted_tokens & cand_tokens) / max(len(wanted_tokens), len(cand_tokens))
    return overlap >= _FUZZY_TOKEN_OVERLAP_MIN


def _count_internal_blank_breaks(lines: list[str]) -> int:
    return sum(1 for _, text in _norm_lines_with_breaks(lines) if text == "")


def _collect_fuzzy_candidates(
    *,
    file_lines: list[str],
    nonempty_file: list[tuple[int, str]],
    wanted_joined: str,
    wanted_tokens: set[str],
    wanted_breaks: int,
    line_count: int,
    min_ratio: float,
    windows: list[tuple[int, int]],
    exclude_spans: list[tuple[int, int]] | None,
) -> list[tuple[float, bool, int, int, int]]:
    scored: list[tuple[float, bool, int, int, int]] = []
    min_k = max(1, line_count - 2)
    max_k = line_count + 2
    for window_idx, (w_s, w_e) in enumerate(windows):
        win_entries = [e for e in nonempty_file if w_s <= e[0] <= w_e]
        n_win = len(win_entries)
        for k in range(min_k, max_k + 1):
            if n_win < k:
                continue
            for i in range(n_win - k + 1):
                s_ln = win_entries[i][0]
                e_ln = win_entries[i + k - 1][0]
                if _overlaps_any(s_ln, e_ln, exclude_spans):
                    continue
                cand_joined = "\n".join(e[1] for e in win_entries[i : i + k])
                if not _passes_token_overlap_prefilter(wanted_tokens, _fuzzy_tokens(cand_joined)):
                    continue
                sm = SequenceMatcher(None, wanted_joined, cand_joined)
                if sm.quick_ratio() < min_ratio:
                    continue
                ratio = sm.ratio()
                if file_lines and _count_internal_blank_breaks(file_lines[s_ln - 1 : e_ln]) != wanted_breaks:
                    ratio -= _FUZZY_BREAK_MISMATCH_PENALTY
                if ratio >= min_ratio:
                    scored.append((ratio, k != line_count, s_ln, e_ln, window_idx))
    return scored


def _locate_fuzzy_span(
    nonempty_file: list[tuple[int, str]],
    wanted_norm: list[str],
    windows: list[tuple[int, int]],
    prefer_line: int | None,
    *,
    file_lines: list[str] | None = None,
    wanted_breaks: int = 0,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Fuzzy line-sequence match for slightly paraphrased or mis-wrapped SEARCH blocks."""
    line_count = len(wanted_norm)
    if line_count == 0 or (
        line_count == 1 and len(wanted_norm[0]) < _FUZZY_SINGLE_LINE_MIN_CHARS
    ):
        return None
    min_ratio = _FUZZY_SINGLE_LINE_MIN_RATIO if line_count == 1 else _FUZZY_MIN_RATIO
    wanted_joined = "\n".join(wanted_norm)
    scored = _collect_fuzzy_candidates(
        file_lines=file_lines or [],
        nonempty_file=nonempty_file,
        wanted_joined=wanted_joined,
        wanted_tokens=_fuzzy_tokens(wanted_joined),
        wanted_breaks=wanted_breaks,
        line_count=line_count,
        min_ratio=min_ratio,
        windows=windows,
        exclude_spans=exclude_spans,
    )
    if not scored:
        return None
    best_ratio = max(item[0] for item in scored)
    near_best = [item for item in scored if best_ratio - item[0] <= _FUZZY_AMBIGUITY_MARGIN]

    def _dist(s_ln: int, e_ln: int) -> int:
        if prefer_line is None or s_ln <= prefer_line <= e_ln:
            return 0
        return min(abs(prefer_line - s_ln), abs(prefer_line - e_ln))

    near_best.sort(
        key=lambda item: (-round(item[0], 6), item[1], _dist(item[2], item[3]), -item[4], item[2])
    )
    best = near_best[0]
    best_s, best_e = best[2], best[3]
    if prefer_line is None and any(e_ln < best_s or s_ln > best_e for _, _, s_ln, e_ln, _ in near_best[1:]):
        return None
    return best_s, best_e


def _locate_search_span(
    file_text: str,
    snippet: str,
    *,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
    prefer_line: int | None = None,
    repl: str | None = None,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int, str] | None:
    """Locate a SEARCH snippet with staged fallbacks: exact, stripped, normalized, ellipsis, fuzzy.

    Returns 1-based (start_line, end_line, file_slice) anchored on the actual file text.
    """
    eol = _detect_eol(file_text)
    norm_file_text = _normalize_newlines(file_text)
    norm_snippet = _normalize_newlines(snippet)
    file_lines = norm_file_text.splitlines()
    if not norm_snippet.strip():
        if not norm_file_text.strip() and repl:
            end_line = max(1, len(file_lines))
            if not _overlaps_any(1, end_line, exclude_spans):
                if file_lines:
                    wins = _resolve_search_windows(
                        len(file_lines), window=window, search_windows=search_windows
                    )
                    if not wins:
                        return None
                elif search_windows is not None and not search_windows:
                    return None
                return 1, end_line, file_text
        return None

    def slice_file(start_line: int, end_line: int) -> str:
        return eol.join(file_lines[start_line - 1 : end_line])

    span = _locate_line_span(
        norm_file_text,
        norm_snippet,
        window=window,
        search_windows=search_windows,
        prefer_line=prefer_line,
        exclude_spans=exclude_spans,
    )
    if span is not None:
        return span[0], span[1], slice_file(*span)

    snippet_lines = norm_snippet.split("\n")
    wanted = [line.strip() for line in snippet_lines]
    windows = _resolve_search_windows(
        len(file_lines), window=window, search_windows=search_windows
    )
    if not windows:
        return None
    count = len(wanted)
    matches: list[tuple[int, int, int]] = []
    for window_idx, (first, last) in enumerate(windows):
        for start in range(first, last - count + 2):
            end = start + count - 1
            if _overlaps_any(start, end, exclude_spans):
                continue
            candidate = file_lines[start - 1 : end]
            if [line.strip() for line in candidate] == wanted:
                matches.append((start, end, window_idx))
    if matches:
        chosen = _pick_best_span(matches, prefer_line)
        return chosen[0], chosen[1], slice_file(*chosen)

    norm_span = _locate_normalized_span(
        file_lines,
        snippet_lines,
        windows,
        prefer_line,
        exclude_spans=exclude_spans,
    )
    if norm_span is not None:
        return norm_span[0], norm_span[1], slice_file(*norm_span)

    nonempty_file = _nonempty_norm_lines(file_lines)
    ellipsis_span = _locate_ellipsis_span(
        nonempty_file,
        snippet_lines,
        windows,
        prefer_line,
        repl=repl,
        exclude_spans=exclude_spans,
    )
    if ellipsis_span is not None:
        return ellipsis_span[0], ellipsis_span[1], slice_file(*ellipsis_span)

    has_ellipsis = any(_ELLIPSIS_LINE_RE.match(l.strip()) for l in snippet_lines) or (
        repl is not None and any(_ELLIPSIS_LINE_RE.match(l.strip()) for l in repl.splitlines())
    )
    if not has_ellipsis:
        wanted_norm = [_normalize_ws(l) for l in snippet_lines if l.strip()]
        fuzzy_span = _locate_fuzzy_span(
            nonempty_file,
            wanted_norm,
            windows,
            prefer_line,
            file_lines=file_lines,
            wanted_breaks=_count_internal_blank_breaks(snippet_lines),
            exclude_spans=exclude_spans,
        )
        if fuzzy_span is not None:
            return fuzzy_span[0], fuzzy_span[1], slice_file(*fuzzy_span)

    return None


_MIN_SUBLINE_ANCHOR_CHARS = 16


def _locate_single_line_substring(
    file_text: str,
    snippet: str,
    repl: str,
    *,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int, str, str] | None:
    """Anchor a unique single-line substring SEARCH block onto its enclosing line.

    Returns (line_no, line_no, full_original_line, full_replacement_line) only when
    the single-line snippet appears verbatim exactly once across all allowed lines,
    preserving the untouched prefix and suffix of long unwrapped LaTeX paragraphs.
    """
    norm_snippet = _normalize_newlines(snippet)
    if "\n" in norm_snippet:
        return None
    stripped_snippet = norm_snippet.strip()
    if len(stripped_snippet) < _MIN_SUBLINE_ANCHOR_CHARS:
        return None

    norm_file_text = _normalize_newlines(file_text)
    file_lines = norm_file_text.splitlines()
    windows = _resolve_search_windows(
        len(file_lines), window=window, search_windows=search_windows
    )
    if not windows:
        return None

    norm_repl = _normalize_newlines(repl)
    stripped_repl = norm_repl.strip() if norm_snippet != stripped_snippet else norm_repl
    seen_lines: set[int] = set()
    matches: list[tuple[int, str, str]] = []
    for first, last in windows:
        for line_no in range(first, last + 1):
            if line_no in seen_lines or _overlaps_any(line_no, line_no, exclude_spans):
                continue
            seen_lines.add(line_no)
            line = file_lines[line_no - 1]
            needle = norm_snippet if norm_snippet in line else (
                stripped_snippet if stripped_snippet in line else ""
            )
            if not needle:
                continue
            if line.count(needle) != 1:
                return None
            repl_sub = norm_repl if needle == norm_snippet else stripped_repl
            matches.append((line_no, line, line.replace(needle, repl_sub, 1)))
            if len(matches) > 1:
                return None

    if len(matches) != 1:
        return None
    line_no, orig_line, repl_line = matches[0]
    return line_no, line_no, orig_line, repl_line


def _find_env_candidates(
    file_lines: list[str],
    windows: list[tuple[int, int]],
    env: str,
    exclude_spans: list[tuple[int, int]] | None,
) -> list[tuple[int, int, int]]:
    begin_tok = f"\\begin{{{env}}}"
    end_tok = f"\\end{{{env}}}"
    candidates: list[tuple[int, int, int]] = []
    for window_idx, (w_s, w_e) in enumerate(windows):
        depth = 0
        start_ln: int | None = None
        for ln in range(w_s, w_e + 1):
            code = _code_portion(file_lines[ln - 1]).strip()
            if not code:
                continue
            if begin_tok in code:
                if depth == 0:
                    start_ln = ln
                depth += code.count(begin_tok)
            if end_tok in code and depth > 0:
                depth -= code.count(end_tok)
                if depth <= 0 and start_ln is not None:
                    if not _overlaps_any(start_ln, ln, exclude_spans):
                        candidates.append((start_ln, ln, window_idx))
                    depth = 0
                    start_ln = None
    return candidates


def _locate_code_fence_anchor(
    file_text: str,
    repl: str,
    *,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
    prefer_line: int | None = None,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int, str] | None:
    """Try to anchor a fenced LaTeX block to a matching environment in file_text."""
    eol = _detect_eol(file_text)
    norm_repl = _normalize_newlines(repl)
    repl_code_lines = [
        _code_portion(l).strip() for l in norm_repl.splitlines() if _code_portion(l).strip()
    ]
    if len(repl_code_lines) < 2:
        return None
    file_lines = _normalize_newlines(file_text).splitlines()
    windows = _resolve_search_windows(
        len(file_lines), window=window, search_windows=search_windows
    )
    if not windows:
        return None

    begin_m = _BEGIN_ENV_RE.match(_normalize_ws(repl_code_lines[0]))
    end_m = _END_ENV_RE.match(_normalize_ws(repl_code_lines[-1]))
    if not (begin_m and end_m and begin_m.group(1) == end_m.group(1)):
        return None

    candidates = _find_env_candidates(file_lines, windows, begin_m.group(1), exclude_spans)
    if not candidates:
        return None

    repl_joined = "\n".join(repl_code_lines)
    scored = [
        (
            SequenceMatcher(
                None,
                repl_joined,
                "\n".join(
                    _code_portion(l).strip()
                    for l in file_lines[s_ln - 1 : e_ln]
                    if _code_portion(l).strip()
                ),
            ).ratio(),
            s_ln,
            e_ln,
            w_idx,
        )
        for s_ln, e_ln, w_idx in candidates
    ]

    best_ratio = max(x[0] for x in scored)
    if best_ratio < _CODE_FENCE_MIN_RATIO:
        return None
    top = [(s, e, w) for r, s, e, w in scored if best_ratio - r <= _CODE_FENCE_AMBIGUITY_MARGIN]
    if len(top) > 1 and prefer_line is None:
        return None
    chosen = _pick_best_span(top, prefer_line)
    return chosen[0], chosen[1], eol.join(file_lines[chosen[0] - 1 : chosen[1]])


def _strip_diff_prefix(raw_path: str) -> str | None:
    cleaned = raw_path.strip().split("\t")[0].strip()
    if not cleaned or cleaned == "/dev/null":
        return None
    if cleaned.startswith(("a/", "b/")):
        return cleaned[2:]
    return cleaned


def _parse_unified_diff_hunks_with_hints(
    diff_body: str,
) -> list[UnifiedDiffHunk]:
    """Parse a unified diff into UnifiedDiffHunk objects with line and path hints."""
    hunks: list[UnifiedDiffHunk] = []
    orig_lines: list[str] = []
    repl_lines: list[str] = []
    in_hunk = False
    old_remaining = 0
    new_remaining = 0
    line_hint: int | None = None
    path_hint: str | None = None
    lines = _normalize_newlines(diff_body).splitlines()

    def flush() -> None:
        nonlocal orig_lines, repl_lines
        while orig_lines and repl_lines and orig_lines[-1] == "" and repl_lines[-1] == "":
            orig_lines.pop()
            repl_lines.pop()
        if in_hunk and (orig_lines or repl_lines):
            hunks.append(
                UnifiedDiffHunk(
                    original_text="\n".join(orig_lines),
                    replacement_text="\n".join(repl_lines),
                    line_hint=line_hint,
                    path_hint=path_hint,
                    orig_line_count=len(orig_lines),
                    repl_line_count=len(repl_lines),
                )
            )
        orig_lines = []
        repl_lines = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        hunk_finished = (not in_hunk) or (
            old_remaining <= 0
            and new_remaining <= 0
            and any(_UNIFIED_HUNK_HDR_RE.match(l) for l in lines[idx + 2 :])
        )
        if (
            hunk_finished
            and line.startswith("--- ")
            and idx + 1 < len(lines)
            and lines[idx + 1].startswith("+++ ")
        ):
            flush()
            in_hunk = False
            plus_hint = _strip_diff_prefix(lines[idx + 1][4:])
            minus_hint = _strip_diff_prefix(line[4:])
            path_hint = plus_hint or minus_hint
            idx += 2
            continue
        hdr = _UNIFIED_HUNK_HDR_RE.match(line)
        if hdr is not None:
            flush()
            in_hunk = True
            line_hint = int(hdr.group(1))
            old_remaining = int(hdr.group(2)) if hdr.group(2) is not None else 1
            new_remaining = int(hdr.group(4)) if hdr.group(4) is not None else 1
            idx += 1
            continue
        if not in_hunk:
            idx += 1
            continue
        if line.startswith("\\ No newline"):
            idx += 1
            continue
        if line.startswith("-"):
            orig_lines.append(line[1:])
            old_remaining -= 1
        elif line.startswith("+"):
            repl_lines.append(line[1:])
            new_remaining -= 1
        elif line.startswith(" ") or line == "":
            content = line[1:] if line.startswith(" ") else ""
            orig_lines.append(content)
            repl_lines.append(content)
            old_remaining -= 1
            new_remaining -= 1
        idx += 1
    flush()
    return hunks


def _extract_preamble(text: str) -> str | None:
    """Return the text before the first \\begin{document}, or None."""
    from app.ai.manuscript_context import extract_preamble

    normalized = _normalize_newlines(text)
    with_marker = extract_preamble(normalized)
    if not with_marker:
        return None
    lines = with_marker.splitlines()
    if not lines:
        return None
    last_line = lines[-1]
    pos = _code_portion(last_line).find("\\begin{document}")
    prefix = last_line[:pos].rstrip() if pos != -1 else last_line
    kept = lines[:-1]
    if prefix:
        kept.append(prefix)
    preamble = "\n".join(kept).rstrip("\n")
    return preamble or None


def _has_orig_and_repl(hunk: UnifiedDiffHunk) -> tuple[bool, bool]:
    has_orig = (
        hunk.orig_line_count > 0
        if hunk.orig_line_count is not None
        else bool(hunk.original_text)
    )
    has_repl = (
        hunk.repl_line_count > 0
        if hunk.repl_line_count is not None
        else bool(hunk.replacement_text)
    )
    return has_orig, has_repl


def _find_containing_window(
    line_no: int, allowed_windows: list[tuple[int, int]]
) -> tuple[int, int] | None:
    for w_s, w_e in allowed_windows:
        if w_s <= line_no <= w_e:
            return w_s, w_e
    return None


def _resolve_blank_only_orig(
    lines: list[str],
    hunk: UnifiedDiffHunk,
    *,
    has_repl: bool,
    allowed_windows: list[tuple[int, int]] | None = None,
) -> tuple[str, str, int | None] | None:
    windows = (
        allowed_windows
        if allowed_windows is not None
        else ([(1, len(lines))] if lines else [])
    )
    orig_count = (
        hunk.orig_line_count
        if hunk.orig_line_count is not None
        else len(hunk.original_text.split("\n"))
    )
    if orig_count <= 0 or not lines or not windows:
        return None
    if hunk.line_hint is not None:
        hinted_line = max(1, min(len(lines), hunk.line_hint))
        if _find_containing_window(hinted_line, windows) is None:
            return None
    hint_idx = max(0, min(len(lines) - orig_count, (hunk.line_hint or 1) - 1))
    candidates: list[tuple[int, tuple[int, int]]] = []
    for w_s, w_e in windows:
        for start in range(w_s - 1, w_e - orig_count + 1):
            if all(not lines[start + off].strip() for off in range(orig_count)):
                candidates.append((start, (w_s, w_e)))
    if not candidates:
        return None
    del_start, (w_s, w_e) = min(candidates, key=lambda item: (abs(item[0] - hint_idx), item[0]))
    del_end = del_start + orig_count
    repl_items = hunk.replacement_text.split("\n") if has_repl else []

    back = next((i for i in range(del_start - 1, w_s - 2, -1) if lines[i].strip()), None)
    if back is not None:
        anchor_slice = "\n".join(lines[back:del_end])
        new_slice = "\n".join([*lines[back:del_start], *repl_items])
        return anchor_slice, new_slice, back + 1

    fwd = next((i for i in range(del_end, w_e) if lines[i].strip()), None)
    if fwd is not None:
        anchor_slice = "\n".join(lines[del_start : fwd + 1])
        new_slice = "\n".join([*repl_items, *lines[del_end : fwd + 1]])
        return anchor_slice, new_slice, del_start + 1

    # All-blank file: replace across the whole blank buffer when deletion changes line count.
    if (w_s, w_e) == (1, len(lines)):
        anchor_slice = "\n".join(lines)
        new_slice = "\n".join([*lines[:del_start], *repl_items, *lines[del_end:]])
        if anchor_slice == new_slice:
            return None
        return anchor_slice, new_slice, 1
    return None


@dataclass(frozen=True)
class _PureInsertAnchor:
    anchor_start: int
    anchor_end: int
    anchor_slice: str
    position: str  # "before" | "after"
    inserted_text: str


def _compute_pure_insert_anchor(
    lines: list[str],
    hunk: UnifiedDiffHunk,
    *,
    allowed_windows: list[tuple[int, int]] | None = None,
) -> _PureInsertAnchor | None:
    windows = (
        allowed_windows
        if allowed_windows is not None
        else ([(1, len(lines))] if lines else [])
    )
    if not windows or not lines:
        return None
    hint = hunk.line_hint if hunk.line_hint is not None else 1
    if hint <= 0:
        win = _find_containing_window(1, windows)
        if win is None:
            return None
        _w_s, w_e = win
        first_nonempty = next((i for i in range(0, w_e) if lines[i].strip()), None)
        if first_nonempty is None:
            return None
        anchor_slice = "\n".join(lines[: first_nonempty + 1])
        return _PureInsertAnchor(
            anchor_start=1,
            anchor_end=first_nonempty + 1,
            anchor_slice=anchor_slice,
            position="before",
            inserted_text=hunk.replacement_text,
        )
    idx = max(1, min(len(lines), hint))
    win = _find_containing_window(idx, windows)
    if win is None:
        return None
    w_s, w_e = win
    if lines[idx - 1].strip():
        return _PureInsertAnchor(
            anchor_start=idx,
            anchor_end=idx,
            anchor_slice=lines[idx - 1],
            position="after",
            inserted_text=hunk.replacement_text,
        )
    back = next((i for i in range(idx - 1, w_s - 2, -1) if lines[i].strip()), None)
    if back is not None:
        anchor_slice = "\n".join(lines[back:idx])
        return _PureInsertAnchor(
            anchor_start=back + 1,
            anchor_end=idx,
            anchor_slice=anchor_slice,
            position="after",
            inserted_text=hunk.replacement_text,
        )
    fwd = next((i for i in range(idx, w_e) if lines[i].strip()), None)
    if fwd is not None:
        anchor_slice = "\n".join(lines[idx - 1 : fwd + 1])
        return _PureInsertAnchor(
            anchor_start=idx,
            anchor_end=fwd + 1,
            anchor_slice=anchor_slice,
            position="before",
            inserted_text=hunk.replacement_text,
        )
    return None


def _shift_pure_insert_anchor(
    anchor: _PureInsertAnchor,
    lines: list[str],
    occupied_spans: list[tuple[int, int]],
    allowed_windows: list[tuple[int, int]],
) -> _PureInsertAnchor:
    """Shift a pure-insert anchor away from occupied spans while staying inside its window."""
    if not _overlaps_any(anchor.anchor_start, anchor.anchor_end, occupied_spans):
        return anchor
    win = _find_containing_window(anchor.anchor_start, allowed_windows)
    if win is None:
        return anchor
    w_s, w_e = win
    if anchor.position == "after" and anchor.anchor_end < w_e:
        fwd = next((i for i in range(anchor.anchor_end, w_e) if lines[i].strip()), None)
        if fwd is not None and not _overlaps_any(anchor.anchor_end + 1, fwd + 1, occupied_spans):
            return _PureInsertAnchor(
                anchor_start=anchor.anchor_end + 1,
                anchor_end=fwd + 1,
                anchor_slice="\n".join(lines[anchor.anchor_end : fwd + 1]),
                position="before",
                inserted_text=anchor.inserted_text,
            )
    if anchor.position == "before" and anchor.anchor_start > w_s:
        back = next((i for i in range(anchor.anchor_start - 2, w_s - 2, -1) if lines[i].strip()), None)
        if back is not None and not _overlaps_any(back + 1, anchor.anchor_start - 1, occupied_spans):
            return _PureInsertAnchor(
                anchor_start=back + 1,
                anchor_end=anchor.anchor_start - 1,
                anchor_slice="\n".join(lines[back : anchor.anchor_start - 1]),
                position="after",
                inserted_text=anchor.inserted_text,
            )
    return anchor


def _compose_pure_insert_pairs(
    anchors: list[_PureInsertAnchor],
    lines: list[str],
) -> list[tuple[str, str, int | None]]:
    """Merge overlapping or boundary-touching pure-insert anchors into disjoint pairs."""
    if not anchors:
        return []
    indexed = sorted(
        enumerate(anchors),
        key=lambda item: (item[1].anchor_start, item[1].anchor_end, item[0]),
    )
    components: list[tuple[int, int, int, list[tuple[int, _PureInsertAnchor]]]] = []
    for orig_idx, anchor in indexed:
        if components:
            min_idx, comp_start, comp_end, members = components[-1]
            has_after_at_end = any(
                m.position == "after" and m.anchor_end == comp_end for _, m in members
            )
            overlaps = anchor.anchor_start <= comp_end
            shares_gap = (
                anchor.anchor_start == comp_end + 1
                and has_after_at_end
                and anchor.position == "before"
            )
            if overlaps or shares_gap:
                members.append((orig_idx, anchor))
                components[-1] = (
                    min(min_idx, orig_idx),
                    comp_start,
                    max(comp_end, anchor.anchor_end),
                    members,
                )
                continue
        components.append((orig_idx, anchor.anchor_start, anchor.anchor_end, [(orig_idx, anchor)]))

    components.sort(key=lambda comp: comp[0])
    pairs: list[tuple[str, str, int | None]] = []
    for _min_idx, comp_start, comp_end, members in components:
        inserts_by_gap: dict[int, list[str]] = {}
        for _orig_idx, anchor in sorted(members, key=lambda item: item[0]):
            gap = anchor.anchor_start - 1 if anchor.position == "before" else anchor.anchor_end
            inserts_by_gap.setdefault(gap, []).append(anchor.inserted_text)
        anchor_slice = "\n".join(lines[comp_start - 1 : comp_end])
        rep_parts: list[str] = []
        for line_idx in range(comp_start - 1, comp_end):
            rep_parts.extend(inserts_by_gap.get(line_idx, ()))
            rep_parts.append(lines[line_idx])
        rep_parts.extend(inserts_by_gap.get(comp_end, ()))
        pairs.append((anchor_slice, "\n".join(rep_parts), comp_start))
    return pairs


def resolve_unified_diff_pair(
    file_text: str,
    hunk: UnifiedDiffHunk,
    *,
    expected_file_path: str,
    project_files: list[str] | None = None,
    known_normalized: AbstractSet[str] | None = None,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
) -> tuple[str, str, int | None] | None:
    """Convert a parsed UnifiedDiffHunk into an anchorable (orig, repl, prefer_line) tuple."""
    if hunk.path_hint and not paths_refer_to_same_file(
        expected_file_path,
        hunk.path_hint,
        project_files=project_files,
        known_normalized=known_normalized,
    ):
        return None

    has_orig, has_repl = _has_orig_and_repl(hunk)
    norm_file = _normalize_newlines(file_text)
    lines = norm_file.splitlines()
    allowed_windows = _resolve_search_windows(
        len(lines), window=window, search_windows=search_windows
    )

    if has_orig:
        if hunk.original_text.strip():
            return (
                hunk.original_text,
                hunk.replacement_text,
                hunk.line_hint if hunk.line_hint and hunk.line_hint >= 1 else None,
            )
        return _resolve_blank_only_orig(
            lines, hunk, has_repl=has_repl, allowed_windows=allowed_windows
        )

    # Pure insertion: borrow an adjacent non-empty line unless the file has none.
    if not has_repl:
        return None
    if not norm_file.strip():
        if lines:
            if not allowed_windows:
                return None
        elif search_windows is not None and not search_windows:
            return None
        return "", hunk.replacement_text, 1

    anchor = _compute_pure_insert_anchor(lines, hunk, allowed_windows=allowed_windows)
    if anchor is None:
        return None
    if anchor.position == "before":
        return (
            anchor.anchor_slice,
            f"{anchor.inserted_text}\n{anchor.anchor_slice}",
            anchor.anchor_start,
        )
    return (
        anchor.anchor_slice,
        f"{anchor.anchor_slice}\n{anchor.inserted_text}",
        anchor.anchor_start,
    )


def resolve_unified_diff_pairs(
    file_text: str,
    hunks: list[UnifiedDiffHunk],
    *,
    expected_file_path: str,
    project_files: list[str] | None = None,
    known_normalized: AbstractSet[str] | None = None,
    window: tuple[int, int] | None = None,
    search_windows: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[str, str, int | None]], int]:
    """Resolve unified hunks for one file, composing shared pure-insertion anchors."""
    norm_file = _normalize_newlines(file_text)
    lines = norm_file.splitlines()
    allowed_windows = _resolve_search_windows(
        len(lines), window=window, search_windows=search_windows
    )
    resolved: list[tuple[str, str, int | None]] = []
    occupied_spans: list[tuple[int, int]] = []
    pure_inserts: list[_PureInsertAnchor] = []
    skipped = 0

    for hunk in hunks:
        if hunk.path_hint and not paths_refer_to_same_file(
            expected_file_path,
            hunk.path_hint,
            project_files=project_files,
            known_normalized=known_normalized,
        ):
            skipped += 1
            continue
        has_orig, has_repl = _has_orig_and_repl(hunk)
        if not has_orig and has_repl and norm_file.strip():
            anchor = _compute_pure_insert_anchor(lines, hunk, allowed_windows=allowed_windows)
            if anchor is None:
                skipped += 1
                continue
            pure_inserts.append(anchor)
            continue
        pair = resolve_unified_diff_pair(
            file_text,
            hunk,
            expected_file_path=expected_file_path,
            project_files=project_files,
            known_normalized=known_normalized,
            window=window,
            search_windows=search_windows,
        )
        if pair is None:
            skipped += 1
            continue
        resolved.append(pair)
        located = _locate_search_span(
            file_text,
            pair[0],
            window=window,
            search_windows=search_windows,
            prefer_line=pair[2],
            repl=pair[1],
            exclude_spans=occupied_spans,
        )
        if located is not None:
            occupied_spans.append((located[0], located[1]))

    # Shift pure inserts away from lines already claimed by non-insert hunks if an adjacent line is free.
    adjusted_inserts = [
        _shift_pure_insert_anchor(anchor, lines, occupied_spans, allowed_windows)
        for anchor in pure_inserts
    ]
    resolved.extend(_compose_pure_insert_pairs(adjusted_inserts, lines))

    return resolved, skipped
