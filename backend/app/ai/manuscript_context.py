"""Tiered manuscript context for chat.

An 80-page manuscript stays accurate when each turn sends a short editable window,
the root preamble when that window does not already include it, and an outline
only when the active file is too long to send whole. SEARCH blocks can only
anchor text that appears in the editable window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import secrets
from typing import Any, Literal

from app.ai.apply_patch import _normalize_rel_path

# Short files fit comfortably in a single turn without index routing.
SHORT_FILE_LINES = 200
# A manuscript chapter fits under this for global intents; above it, route to index.
GLOBAL_FILE_MAX_LINES = 800
# Backward-compatible alias kept at 200 lines so section-mode outline checks trigger after SHORT_FILE_LINES.
LONG_FILE_LINES = SHORT_FILE_LINES
# Lines of context on each side of a selection (~40 lines around the passage).
SELECTION_PAD_LINES = 20
# Cap for the cursor section when that section is itself long.
SECTION_MAX_LINES = 160

ContextMode = Literal["selection", "section", "file", "index"]

_NO_EDIT_PROFILE_IDS = frozenset({"verify_claim", "explain_math", "explain"})
_EDIT_ROLES = frozenset(
    {"writing", "synthesis", "proofreading", "quick_action", "compile_autofix"}
)
_INDEXABLE_EXTENSIONS = frozenset({".tex", ".bib"})

_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_HEADING_RE = re.compile(
    r"\\(?P<cmd>subsubsection|subsection|section|chapter|part)\*?(?:\[[^\]]*\])?\{"
)
_OUTLINE_HEADING_RE = _HEADING_RE
_VERBATIM_BEGIN_RE = re.compile(
    r"\\begin\{(?P<env>verbatim\*?|lstlisting|minted)\}"
)
_VERBATIM_END_RE = re.compile(
    r"\\end\{(?P<env>verbatim\*?|lstlisting|minted)\}"
)
_HEADING_RANK = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
}
_MARKER_PLACEHOLDER = "[quoted block marker]"


@dataclass(frozen=True)
class ManuscriptContext:
    mode: ContextMode
    window_text: str
    window_start: int
    window_end: int
    parts: list[str]
    quote_markers: tuple[str, ...] = ()


_CURSOR_LOCAL_RE = re.compile(
    r"\b(?:"
    r"at\s+(?:the\s+)?cursor"
    r"|this\s+(?:paragraph|sentence|line)"
    r"|right\s+here"
    r"|at\s+this\s+point"
    r"|around\s+line"
    r")\b",
    re.IGNORECASE,
)

_GLOBAL_INTENT_RE = re.compile(
    r"\b(?:"
    r"proofread(?:ing)?"
    r"|summari[sz]e"
    r"|summary"
    r"|entire\s+(?:file|document|manuscript|paper|thesis|chapter)"
    r"|whole\s+(?:file|document|manuscript|paper|thesis|chapter)"
    r"|review\s+the\s+whole"
    r"|for\s+every\b"
    r"|every\s+(?:referenced|linked|included|cited|file|path|link|image|figure|occurrence|instance|todo)\b"
    r"|everywhere"
    r"|throughout\s+the\s+(?:file|document|manuscript|paper|thesis|chapter)"
    r"|across\s+the\s+(?:file|document|manuscript|paper|thesis|chapter)"
    r"|(?:update|replace|change|fix|check|find|rename|move)\s+(?:all|these|the)\s+(?:todos?|placeholders?|missing\s+citations?|citations?|references?|occurrences|instances)\b"
    r"|\b(?:todos?|placeholders?)\s+(?:in|throughout|across)\s+(?:the\s+)?(?:text|file|document|manuscript|paper|thesis|chapter|\S+\.tex)\b"
    r"|(?:update|replace|change|fix|check|find|rename|move)\s+all\b"
    r"|all\s+(?:occurrences|instances|paths|links|references|files|images|figures|citations|todos?|placeholders?)\b"
    r")\b",
    re.IGNORECASE,
)


def is_cursor_local_intent(prompt: str) -> bool:
    """Return True when the prompt explicitly refers to the cursor location."""
    return bool(_CURSOR_LOCAL_RE.search(prompt or ""))


def is_global_intent(prompt: str, profile_id: str, role: str) -> bool:
    """Return True for proofreading or prompts that ask to inspect the whole file."""
    if profile_id == "proofreading" or role == "proofreading":
        return True
    return bool(_GLOBAL_INTENT_RE.search(prompt or ""))


def wants_edit_contract(profile_id: str, role: str) -> bool:
    """Editing profiles ask for SEARCH/REPLACE. Claim checks and math explainers do not."""
    if profile_id in _NO_EDIT_PROFILE_IDS:
        return False
    return role in _EDIT_ROLES


def _code_portion(line: str) -> str:
    return _COMMENT_RE.sub("", line)


def extract_preamble(tex: str) -> str:
    """Return the root file through the \\begin{document} line, or empty when there is none."""
    lines = tex.splitlines()
    for index, line in enumerate(lines):
        if "\\begin{document}" in _code_portion(line):
            return "\n".join(lines[: index + 1])
    return ""


def format_outline(nodes: list) -> str:
    """Flatten an outline tree into a short map. Nodes are OutlineNode-like."""
    lines: list[str] = []

    def walk(items: list, depth: int) -> None:
        for node in items:
            title = str(getattr(node, "title", "")).replace("\n", " ")
            level = getattr(node, "level", "section")
            file_path = getattr(node, "file_path", "")
            line_number = getattr(node, "line_number", 1)
            lines.append(f"{'  ' * depth}- {level}: {title} ({file_path}:{line_number})")
            children = getattr(node, "children", None) or []
            if children:
                walk(children, depth + 1)

    walk(nodes, 0)
    return "\n".join(lines)


def has_valid_selection(selection: dict[str, Any] | None) -> bool:
    """Return True when selection has non-blank text or a positive integer start_line without blank text."""
    if not isinstance(selection, dict):
        return False
    raw_text = selection.get("text")
    if raw_text is not None:
        return bool(str(raw_text).strip())
    raw_start = selection.get("start_line")
    if raw_start is not None and not isinstance(raw_start, bool):
        try:
            return int(raw_start) >= 1
        except (TypeError, ValueError):
            return False
    return False


def selection_span(text: str, selection: dict | None) -> tuple[int, int] | None:
    """1-based inclusive line span for a selection, preferring lines that still contain its text."""
    if not isinstance(selection, dict):
        return None
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm_text.splitlines()
    total = len(lines)
    raw_snippet = selection.get("text")
    snippet = (
        str(raw_snippet).replace("\r\n", "\n").replace("\r", "\n")
        if raw_snippet is not None
        else ""
    )
    if raw_snippet is not None and not snippet.strip():
        return None
    raw_start = selection.get("start_line")
    raw_end = selection.get("end_line")
    if total and raw_start is not None and not isinstance(raw_start, bool):
        try:
            start = int(raw_start)
            end = int(raw_end if raw_end is not None and not isinstance(raw_end, bool) else start)
        except (TypeError, ValueError):
            start = 0
            end = 0
        if 1 <= start <= total:
            end = max(start, min(end, total))
            sliced = "\n".join(lines[start - 1 : end])
            if raw_snippet is None or snippet in sliced or snippet.strip() in sliced:
                return start, end
    if snippet.strip():
        used = snippet
        pos = norm_text.find(used)
        if pos == -1:
            used = snippet.strip()
            pos = norm_text.find(used) if used else -1
        if pos != -1:
            start = norm_text.count("\n", 0, pos) + 1
            end = start + used.count("\n")
            return start, end
    return None


def _iter_code_lines(lines: list[str]):
    """Yield (line_number, raw, code) outside verbatim, listings, and minted blocks.

    Inside those blocks, % is literal, so the closer is read from the raw line.
    """
    stack: list[str] = []
    for index, line in enumerate(lines, start=1):
        code = _code_portion(line)
        if stack:
            end = _VERBATIM_END_RE.search(line)
            if end is not None and end.group("env") == stack[-1]:
                stack.pop()
            continue
        begin = _VERBATIM_BEGIN_RE.search(code)
        if begin is not None:
            stack.append(begin.group("env"))
            continue
        yield index, line, code


def _heading_title(code: str, match: re.Match[str]) -> str:
    depth = 1
    chars: list[str] = []
    escaped = False
    for ch in code[match.end() :]:
        if escaped:
            chars.append(ch)
            escaped = False
            continue
        if ch == "\\":
            chars.append(ch)
            escaped = True
            continue
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
            chars.append(ch)
        else:
            chars.append(ch)
    return "".join(chars).strip()


def section_bounds(text: str, cursor_line: int, max_lines: int = SECTION_MAX_LINES) -> tuple[int, int]:
    """Line span of the heading that contains the cursor, clipped when that span is long."""
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return 1, 1
    cursor = max(1, min(total, int(cursor_line or 1)))
    headings: list[tuple[int, int]] = []
    for index, _raw, code in _iter_code_lines(lines):
        match = _HEADING_RE.search(code)
        if match is not None:
            headings.append((index, _HEADING_RANK[match.group("cmd")]))

    start = 1
    rank: int | None = None
    for line_no, heading_rank in headings:
        if line_no <= cursor:
            start = line_no
            rank = heading_rank
        else:
            break
    end = total
    for line_no, heading_rank in headings:
        if line_no > start and (rank is None or heading_rank <= rank):
            end = line_no - 1
            break

    if end - start + 1 > max_lines:
        half = max_lines // 2
        new_start = max(start, cursor - half)
        new_end = min(end, new_start + max_lines - 1)
        if new_end - new_start + 1 < max_lines:
            new_start = max(start, new_end - max_lines + 1)
        start, end = new_start, new_end
    return start, end


def _slice(text: str, start: int, end: int) -> str:
    lines = text.splitlines()
    if not lines:
        return ""
    start = max(1, start)
    end = min(len(lines), end)
    return "\n".join(lines[start - 1 : end])


def _norm(path: str) -> str:
    return _normalize_rel_path(path)


def defuse_quote_markers(text: str, markers: tuple[str, ...]) -> str:
    """Replace this turn's end markers so quoted text cannot close a block early."""
    for marker in markers:
        text = text.replace(marker, _MARKER_PLACEHOLDER)
    return text


def _quoted_block(text: str, label: str, end: str, markers: tuple[str, ...]) -> str:
    """Wrap context so a closing fence or end marker inside the buffer cannot end the block."""
    return f"{label}\n{defuse_quote_markers(text, markers)}\n{end}"


def _build_buffer_outline(active_norm: str, active_text: str) -> list:
    from app.latex.outline import OutlineLevel, OutlineNode

    heading_levels: dict[str, OutlineLevel] = {
        "part": "part",
        "chapter": "chapter",
        "section": "section",
        "subsection": "subsection",
        "subsubsection": "subsubsection",
    }
    flat: list[OutlineNode] = []
    for index, _raw, code in _iter_code_lines(active_text.splitlines()):
        match = _HEADING_RE.search(code)
        if match is None:
            continue
        level = heading_levels.get(match.group("cmd"))
        if level is None:
            continue
        flat.append(
            OutlineNode(
                title=_heading_title(code, match),
                level=level,
                file_path=active_norm,
                line_number=index,
            )
        )
    buffer_nodes: list[OutlineNode] = []
    stack: list[OutlineNode] = []
    for node in flat:
        rank = _HEADING_RANK[node.level]
        while stack and _HEADING_RANK[stack[-1].level] >= rank:
            stack.pop()
        if stack:
            stack[-1].children.append(node)
        else:
            buffer_nodes.append(node)
        stack.append(node)
    return buffer_nodes


def _match_buffer_parent(
    owner: Any,
    flat_buffer: list[Any],
    owner_to_buf: dict[int, Any],
) -> Any | None:
    if id(owner) in owner_to_buf:
        return owner_to_buf[id(owner)]
    # Match by exact (title, level) not yet claimed, else nearest line_number with compatible rank.
    claimed_ids = {id(b) for b in owner_to_buf.values()}
    for buf_node in flat_buffer:
        if (
            id(buf_node) not in claimed_ids
            and buf_node.title == owner.title
            and buf_node.level == owner.level
        ):
            owner_to_buf[id(owner)] = buf_node
            return buf_node
    for buf_node in flat_buffer:
        if buf_node.title == owner.title and buf_node.level == owner.level:
            owner_to_buf[id(owner)] = buf_node
            return buf_node
    if not flat_buffer:
        return None
    best = min(
        flat_buffer,
        key=lambda b: (abs(b.line_number - owner.line_number), b.line_number),
    )
    owner_to_buf[id(owner)] = best
    return best


def _find_compatible_ancestor(
    candidate: Any,
    child_rank: int,
    parent_map: dict[int, Any | None],
) -> Any | None:
    cur = candidate
    while cur is not None:
        if _HEADING_RANK[cur.level] < child_rank:
            return cur
        cur = parent_map.get(id(cur))
    return None


def overlay_active_file_outline(nodes: list, active_path: str, active_text: str) -> list:
    """Use the unsaved buffer's headings for the active file. Other files stay on disk."""
    active_norm = _norm(active_path)
    buffer_nodes = _build_buffer_outline(active_norm, active_text)

    flat_buffer: list[Any] = []
    parent_map: dict[int, Any | None] = {}

    def index_buffer(items: list, parent: Any | None) -> None:
        for bnode in items:
            flat_buffer.append(bnode)
            parent_map[id(bnode)] = parent
            if bnode.children:
                index_buffer(bnode.children, bnode)

    index_buffer(buffer_nodes, None)

    kept_under_active: list[tuple[Any, Any]] = []
    insert_container: list[Any] | None = None
    insert_index: int | None = None

    def strip_active(items: list, active_owner: Any | None) -> list:
        nonlocal insert_container, insert_index
        result: list = []
        for node in items:
            children = list(getattr(node, "children", None) or [])
            if _norm(getattr(node, "file_path", "")) == active_norm:
                if insert_container is None:
                    insert_container = result
                    insert_index = len(result)
                strip_active(children, node)
                continue
            if children:
                node.children = strip_active(children, None)
            if active_owner is not None:
                kept_under_active.append((active_owner, node))
            else:
                result.append(node)
        return result

    merged = strip_active(list(nodes), None)
    if insert_container is None:
        insert_container = merged
        insert_index = len(merged)

    owner_to_buf: dict[int, Any] = {}
    fallback_siblings: list[Any] = []
    for owner, kept_node in kept_under_active:
        child_rank = _HEADING_RANK[kept_node.level]
        matched_buf = _match_buffer_parent(owner, flat_buffer, owner_to_buf)
        target_parent = (
            _find_compatible_ancestor(matched_buf, child_rank, parent_map)
            if matched_buf is not None
            else None
        )
        if target_parent is not None:
            target_parent.children.append(kept_node)
        else:
            fallback_siblings.append(kept_node)

    assert insert_index is not None
    insert_container[insert_index:insert_index] = [*buffer_nodes, *fallback_siblings]
    return merged


def _has_begin_document(text: str) -> bool:
    return any("\\begin{document}" in code for _index, _raw, code in _iter_code_lines(text.splitlines()))


def build_manuscript_context(
    *,
    active_path: str,
    root_path: str,
    active_text: str,
    root_text: str,
    selection: dict | None = None,
    cursor_line: int | None = None,
    outline_text: str = "",
    user_prompt: str = "",
    profile_id: str = "",
    role: str = "",
    index_text: str = "",
    active_indexed: bool | None = None,
    allow_index_only: bool = True,
    short_file_lines: int = SHORT_FILE_LINES,
    global_file_max_lines: int = GLOBAL_FILE_MAX_LINES,
    long_file_lines: int | None = None,
) -> ManuscriptContext:
    """Choose the editable window (or index-only map) and read-only blocks for this turn."""
    if long_file_lines is not None:
        short_file_lines = long_file_lines
        global_file_max_lines = long_file_lines

    active_norm = _norm(active_path)
    root_norm = _norm(root_path)
    total = len(active_text.splitlines())
    span = selection_span(active_text, selection)
    is_active_indexed = (
        active_indexed
        if active_indexed is not None
        else Path(active_norm).suffix.lower() in _INDEXABLE_EXTENSIONS
    )

    if span is not None:
        start, end = span
        start = max(1, start - SELECTION_PAD_LINES)
        end = min(max(total, 1), end + SELECTION_PAD_LINES)
        mode: ContextMode = "selection"
    elif cursor_line is not None and is_cursor_local_intent(user_prompt):
        start, end = section_bounds(active_text, cursor_line)
        mode = "section"
    elif total <= short_file_lines or (
        is_global_intent(user_prompt, profile_id, role) and total <= global_file_max_lines
    ):
        start, end = (1, total) if total else (1, 1)
        mode = "file"
    elif allow_index_only and index_text.strip() and is_active_indexed:
        start, end = 0, 0
        mode = "index"
    else:
        start, end = section_bounds(active_text, cursor_line or 1)
        mode = "section"

    window = "" if mode == "index" else _slice(active_text, start, end)
    preamble_source = active_text if active_norm == root_norm else root_text
    preamble = extract_preamble(preamble_source)
    window_has_preamble = (
        mode != "index"
        and active_norm == root_norm
        and (start == 1 or _has_begin_document(window))
    )

    nonce = secrets.token_hex(8)
    index_end = f"--- END PROJECT INDEX {nonce} ---"
    outline_end = f"--- END OUTLINE {nonce} ---"
    preamble_end = f"--- END PREAMBLE {nonce} ---"
    region_end = f"--- END EDITABLE REGION {nonce} ---"
    markers = (index_end, outline_end, preamble_end, region_end)

    parts: list[str] = []
    if mode == "index":
        parts.append(
            _quoted_block(
                index_text.strip(),
                "Project index (map only; inspect specific spans before editing):",
                index_end,
                markers,
            )
        )
    elif mode == "section" and outline_text.strip():
        parts.append(
            _quoted_block(
                outline_text.strip(),
                "Manuscript outline (map only; other sections are not included):",
                outline_end,
                markers,
            )
        )
    if preamble and not window_has_preamble:
        parts.append(
            _quoted_block(
                preamble,
                f"Read-only root preamble ({root_norm}). Do not edit this block.",
                preamble_end,
                markers,
            )
        )
    if mode != "index":
        parts.append(
            _quoted_block(
                window,
                f"Editable region ({active_norm} lines {start}-{end}):",
                region_end,
                markers,
            )
        )
    return ManuscriptContext(
        mode=mode,
        window_text=window,
        window_start=start,
        window_end=end,
        parts=parts,
        quote_markers=markers,
    )
