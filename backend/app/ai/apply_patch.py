"""Apply OpenRouter / OpenAI V4A update diffs and turn them into reviewable spans.

OpenRouter validates the diff, then returns it on an apply_patch_call. This module
applies that diff in memory. It does not write files.
"""

from __future__ import annotations

from collections.abc import Iterable, Set as AbstractSet
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import posixpath
import re


class ApplyPatchError(ValueError):
    """The diff is not a V4A update, or it does not match the file."""


_UNIFIED_HUNK_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,\d+)?\s+@@(?:\s*(.*))?$"
)
_WORKSPACE_PREFIX = "workspace/"


@dataclass
class _Chunk:
    change_context: str | None
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)
    is_end_of_file: bool = False
    line_hint: int | None = None
    fallback_context: str | None = None


def _normalize_rel_path(path: str) -> str:
    value = path.strip().replace("\\", "/")
    if not value:
        return ""
    is_abs = value.startswith("/")
    value = value.strip("/")
    if not value:
        return ""
    norm = posixpath.normpath(value)
    if norm in {"", "."} or norm == ".." or norm.startswith("../"):
        return ""
    if is_abs and norm.startswith(_WORKSPACE_PREFIX):
        stripped = norm[len(_WORKSPACE_PREFIX) :].strip("/")
        if stripped:
            return stripped
    return norm


def paths_refer_to_same_file(
    expected: str,
    actual: str,
    *,
    project_files: Iterable[str] | None = None,
    known_normalized: AbstractSet[str] | None = None,
) -> bool:
    """True when `actual` refers to the same project file as `expected`."""
    wanted = _normalize_rel_path(expected)
    raw_actual = actual.strip().replace("\\", "/")
    is_abs_workspace = raw_actual.startswith("/") and posixpath.normpath(raw_actual.lstrip("/")).startswith(
        _WORKSPACE_PREFIX
    )
    got_raw = posixpath.normpath(raw_actual.strip("/")) if raw_actual.strip("/") else ""
    if not wanted or not got_raw or got_raw in {".", ".."} or got_raw.startswith("../"):
        return False

    known: AbstractSet[str] | None = known_normalized
    if known is None and project_files is not None:
        parsed_known = {_normalize_rel_path(p) for p in project_files}
        parsed_known.discard("")
        known = parsed_known
    if known is not None and got_raw in known and got_raw != wanted:
        return False

    if got_raw == wanted:
        return True
    if is_abs_workspace:
        stripped = got_raw[len(_WORKSPACE_PREFIX) :].strip("/")
        if stripped and (known is None or got_raw not in known):
            return stripped == wanted
    return False


def _pick_hinted_index(candidates: list[int], line_hint: int | None) -> int | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    if line_hint is None:
        return None
    target = max(0, line_hint - 1)
    ranked = sorted(candidates, key=lambda idx: (abs(idx - target), idx))
    if abs(ranked[0] - target) == abs(ranked[1] - target):
        return None
    return ranked[0]


def _locate_chunk_context(
    lines: list[str], change_context: str, cursor: int, line_hint: int | None
) -> int:
    """Locate a @@ context line, searching from cursor first and falling back to line 0."""
    ctx_matches = _seek_line_all(lines, change_context, cursor)
    if line_hint is not None and cursor > 0:
        all_ctx = _seek_line_all(lines, change_context, 0)
        hinted = _pick_hinted_index(all_ctx, line_hint)
        if hinted is not None:
            return hinted
    if ctx_matches:
        found = _pick_hinted_index(ctx_matches, line_hint) if line_hint is not None else ctx_matches[0]
        return found if found is not None else ctx_matches[0]
    all_ctx = _seek_line_all(lines, change_context, 0) if cursor > 0 else []
    found_ctx = _pick_hinted_index(all_ctx, line_hint)
    if found_ctx is None and all_ctx:
        raise ApplyPatchError(f"@@ context {change_context!r} matched multiple locations")
    if found_ctx is None:
        raise ApplyPatchError(f"could not find @@ context {change_context!r}")
    return found_ctx


def _locate_chunk_sequence(lines: list[str], chunk: _Chunk, cursor: int) -> int:
    """Locate `chunk.old_lines`, searching from cursor first unless line_hint precedes cursor."""
    if chunk.line_hint is not None and chunk.line_hint - 1 < cursor:
        all_matches = _seek_sequence_all(lines, chunk.old_lines, 0, eof=chunk.is_end_of_file)
        if not all_matches:
            raise ApplyPatchError("could not locate the lines the diff removes")
        found = _pick_hinted_index(all_matches, chunk.line_hint)
        if found is None:
            raise ApplyPatchError("patch hunk matches multiple locations")
        return found

    seq_matches = _seek_sequence_all(lines, chunk.old_lines, cursor, eof=chunk.is_end_of_file)
    if seq_matches:
        found = _pick_hinted_index(seq_matches, chunk.line_hint) if chunk.line_hint is not None else seq_matches[0]
        if found is None:
            raise ApplyPatchError("patch hunk matches multiple locations")
        return found
    if cursor > 0:
        all_matches = _seek_sequence_all(lines, chunk.old_lines, 0, eof=chunk.is_end_of_file)
        found = _pick_hinted_index(all_matches, chunk.line_hint)
        if found is None and len(all_matches) > 1:
            raise ApplyPatchError("patch hunk matches multiple locations")
        if found is not None:
            return found
    raise ApplyPatchError("could not locate the lines the diff removes")


def _try_optional_context(
    lines: list[str], fallback_context: str, cursor: int, line_hint: int | None
) -> int | None:
    """Locate optional unified @@ header suffix without raising if absent or truncated."""
    ctx_matches = _seek_line_all(lines, fallback_context, cursor)
    if not ctx_matches and cursor > 0:
        ctx_matches = _seek_line_all(lines, fallback_context, 0)
    if not ctx_matches:
        return None
    if line_hint is not None:
        hinted = _pick_hinted_index(ctx_matches, line_hint)
        if hinted is not None:
            return hinted
    return ctx_matches[0] if len(ctx_matches) == 1 else None


def apply_v4a_update(original: str, diff: str) -> str:
    """Return the file text after applying one update_file V4A diff."""
    chunks = _parse_update_chunks(diff)
    eol = "\r\n" if "\r\n" in original else "\n"
    normalized_original = original.replace("\r\n", "\n").replace("\r", "\n")
    had_trailing_eol = normalized_original.endswith("\n")
    lines = normalized_original.splitlines()
    cursor = 0
    for chunk in chunks:
        if chunk.change_context is not None:
            found_ctx = _locate_chunk_context(lines, chunk.change_context, cursor, chunk.line_hint)
            # Keep cursor at found_ctx so an unchanged copy of the @@ line in old_lines matches;
            # pure insertions (no old_lines) insert right after the @@ context line.
            cursor = found_ctx if chunk.old_lines else found_ctx + 1
        elif chunk.fallback_context is not None and not chunk.old_lines and chunk.line_hint is None:
            found_ctx = _try_optional_context(lines, chunk.fallback_context, cursor, chunk.line_hint)
            if found_ctx is not None:
                cursor = found_ctx + 1

        if not chunk.old_lines and not chunk.new_lines:
            raise ApplyPatchError("patch hunk is empty")

        if not chunk.old_lines:
            if (
                chunk.change_context is None
                and chunk.line_hint is not None
                and not chunk.is_end_of_file
            ):
                insert_at = max(0, min(len(lines), chunk.line_hint - 1))
            else:
                insert_at = len(lines) if chunk.is_end_of_file else cursor
            lines[insert_at:insert_at] = chunk.new_lines
            cursor = insert_at + len(chunk.new_lines)
            continue

        if not lines and chunk.old_lines == [""]:
            lines[:] = chunk.new_lines
            cursor = len(chunk.new_lines)
            continue

        search_cursor = cursor
        if chunk.fallback_context is not None and chunk.line_hint is None:
            found_ctx = _try_optional_context(lines, chunk.fallback_context, cursor, None)
            if found_ctx is not None:
                search_cursor = found_ctx
        try:
            found = _locate_chunk_sequence(lines, chunk, search_cursor)
        except ApplyPatchError as exc:
            if (
                chunk.fallback_context is not None
                and "multiple locations" in str(exc)
            ):
                found_ctx = _try_optional_context(lines, chunk.fallback_context, cursor, chunk.line_hint)
                if found_ctx is None:
                    raise
                found = _locate_chunk_sequence(lines, chunk, found_ctx)
            else:
                raise
        lines[found : found + len(chunk.old_lines)] = chunk.new_lines
        cursor = found + len(chunk.new_lines)

    updated = eol.join(lines)
    if lines and had_trailing_eol:
        updated += eol
    return updated


def _borrow_backward_nonempty(
    oi1: int,
    nj1: int,
    old: list[str],
    consumed: set[int],
    equal_old_to_new: dict[int, int],
) -> tuple[int, int] | None:
    cur_o, cur_n = oi1, nj1
    borrowed: list[int] = []
    while (
        cur_o > 0
        and cur_n > 0
        and (cur_o - 1) not in consumed
        and equal_old_to_new.get(cur_o - 1) == cur_n - 1
    ):
        cur_o -= 1
        cur_n -= 1
        borrowed.append(cur_o)
        if old[cur_o].strip():
            consumed.update(borrowed)
            return cur_o, cur_n
    return None


def _borrow_forward_nonempty(
    oi2: int,
    nj2: int,
    old: list[str],
    consumed: set[int],
    equal_old_to_new: dict[int, int],
) -> tuple[int, int] | None:
    cur_o, cur_n = oi2, nj2
    borrowed: list[int] = []
    while (
        cur_o < len(old)
        and cur_o not in consumed
        and equal_old_to_new.get(cur_o) == cur_n
    ):
        borrowed.append(cur_o)
        is_nonempty = bool(old[cur_o].strip())
        cur_o += 1
        cur_n += 1
        if is_nonempty:
            consumed.update(borrowed)
            return cur_o, cur_n
    return None


def _bridge_unanchored_blank_span(
    oi1: int,
    oi2: int,
    nj1: int,
    nj2: int,
    *,
    is_pure_insert: bool,
    old: list[str],
    consumed: set[int],
    equal_old_to_new: dict[int, int],
    raw: list[tuple[int, int, int, int]],
    next_op: tuple[str, int, int, int, int] | None,
) -> tuple[int, int, int, int]:
    """Bridge kept blank lines into an adjacent edit or single aligned line."""
    back_o, back_n = oi1, nj1
    while (
        back_o > 0
        and back_n > 0
        and (back_o - 1) not in consumed
        and equal_old_to_new.get(back_o - 1) == back_n - 1
    ):
        back_o -= 1
        back_n -= 1

    fwd_o, fwd_n = oi2, nj2
    while (
        fwd_o < len(old)
        and fwd_o not in consumed
        and equal_old_to_new.get(fwd_o) == fwd_n
    ):
        fwd_o += 1
        fwd_n += 1

    can_bridge_prev = bool(raw and raw[-1][1] == back_o and raw[-1][3] == back_n)
    prev_has_nonempty = can_bridge_prev and any(
        line.strip() for line in old[raw[-1][0] : raw[-1][1]]
    )
    can_bridge_next = bool(
        next_op is not None and next_op[1] == fwd_o and next_op[3] == fwd_n
    )

    if prev_has_nonempty or (can_bridge_prev and next_op is None):
        consumed.update(range(back_o, oi1))
        return back_o, oi2, back_n, nj2
    if can_bridge_next:
        consumed.update(range(oi2, fwd_o))
        return oi1, fwd_o, nj1, fwd_n
    if can_bridge_prev:
        consumed.update(range(back_o, oi1))
        return back_o, oi2, back_n, nj2
    if is_pure_insert:
        if (
            oi1 > 0
            and nj1 > 0
            and (oi1 - 1) not in consumed
            and equal_old_to_new.get(oi1 - 1) == nj1 - 1
        ):
            consumed.add(oi1 - 1)
            return oi1 - 1, oi2, nj1 - 1, nj2
        if (
            oi2 < len(old)
            and oi2 not in consumed
            and equal_old_to_new.get(oi2) == nj2
        ):
            consumed.add(oi2)
            return oi1, oi2 + 1, nj1, nj2 + 1
    elif back_o < oi1:
        consumed.update(range(back_o, oi1))
        return back_o, oi2, back_n, nj2
    elif fwd_o > oi2:
        consumed.update(range(oi2, fwd_o))
        return oi1, fwd_o, nj1, fwd_n
    return oi1, oi2, nj1, nj2


def changed_line_spans(
    before: str, after: str
) -> list[tuple[int, int, str, str]]:
    """Line spans a reviewer can anchor: (start_line, end_line, original, replacement).

    Insertions and blank-line deletions borrow an unchanged non-empty neighbour so
    the original text is never empty (unless the file itself had no non-empty lines)
    and never equals replacement.
    """
    old = before.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    new = after.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    if old == new:
        return []

    all_ops = SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
    equal_old_to_new: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in all_ops:
        if tag == "equal":
            for offset in range(i2 - i1):
                equal_old_to_new[i1 + offset] = j1 + offset

    ops = [op for op in all_ops if op[0] != "equal"]
    consumed = {index for _, i1, i2, _, _ in ops for index in range(i1, i2)}
    raw: list[tuple[int, int, int, int]] = []
    for op_idx, (_, i1, i2, j1, j2) in enumerate(ops):
        oi1, oi2, nj1, nj2 = i1, i2, j1, j2
        is_pure_insert = oi1 == oi2
        is_blank_span = (
            oi1 < oi2
            and all(not line.strip() for line in old[oi1:oi2])
            and all(not line.strip() for line in new[nj1:nj2])
        )
        if is_pure_insert or is_blank_span:
            back = _borrow_backward_nonempty(oi1, nj1, old, consumed, equal_old_to_new)
            if back is not None:
                oi1, nj1 = back
            else:
                fwd = _borrow_forward_nonempty(oi2, nj2, old, consumed, equal_old_to_new)
                if fwd is not None:
                    oi2, nj2 = fwd
                else:
                    next_op = ops[op_idx + 1] if op_idx + 1 < len(ops) else None
                    oi1, oi2, nj1, nj2 = _bridge_unanchored_blank_span(
                        oi1,
                        oi2,
                        nj1,
                        nj2,
                        is_pure_insert=is_pure_insert,
                        old=old,
                        consumed=consumed,
                        equal_old_to_new=equal_old_to_new,
                        raw=raw,
                        next_op=next_op,
                    )
        raw.append((oi1, oi2, nj1, nj2))

    merged: list[tuple[int, int, int, int]] = []
    for span in raw:
        if merged and span[0] <= merged[-1][1]:
            prev = merged[-1]
            merged[-1] = (
                prev[0],
                max(prev[1], span[1]),
                prev[2],
                max(prev[3], span[3]),
            )
            continue
        merged.append(span)

    eol = "\r\n" if ("\r\n" in before or (not before and "\r\n" in after)) else "\n"
    spans: list[tuple[int, int, str, str]] = []
    for oi1, oi2, nj1, nj2 in merged:
        original = eol.join(old[oi1:oi2])
        replacement = eol.join(new[nj1:nj2])
        if original == replacement:
            continue
        start = oi1 + 1 if oi2 else 1
        end = oi2 if oi2 >= 1 else 1
        spans.append((start, end, original, replacement))
    return spans


def _parse_at_header(line: str) -> tuple[str | None, int | None, str | None]:
    unified = _UNIFIED_HUNK_RE.match(line)
    if unified is not None:
        new_start = int(unified.group(3))
        line_hint = max(1, new_start)
        ctx_raw = (unified.group(4) or "").strip()
        return None, line_hint, (ctx_raw if ctx_raw else None)
    if line.rstrip() == "@@":
        return None, None, None
    if line.startswith("@@ "):
        raw_ctx = line[3:]
        return (raw_ctx if raw_ctx.strip() else None), None, None
    raise ApplyPatchError(f"invalid @@ line: {line!r}")


def _is_between_hunk_blank(lines: list[str], index: int) -> bool:
    for lookahead in range(index + 1, len(lines)):
        nxt = lines[lookahead]
        if nxt == "":
            continue
        return nxt.startswith("@@") or nxt.strip() == "*** End of File"
    return True


def _parse_update_chunks(diff: str) -> list[_Chunk]:
    text = diff.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if any(
        line.strip().startswith("*** Update File:") or line.strip() == "*** Begin Patch"
        for line in lines
    ):
        lines = _unwrap_update_body(lines)

    chunks: list[_Chunk] = []
    current: _Chunk | None = None
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if (
            current is None
            and line.startswith("--- ")
            and idx + 1 < len(lines)
            and lines[idx + 1].startswith("+++ ")
            and any(l.startswith("@@") for l in lines[idx + 2 :])
        ):
            idx += 2
            continue
        if line.startswith("@@"):
            context, line_hint, fallback_context = _parse_at_header(line)
            current = _Chunk(
                change_context=context,
                line_hint=line_hint,
                fallback_context=fallback_context,
            )
            chunks.append(current)
            idx += 1
            continue
        if line.strip() == "*** End of File":
            if current is None:
                raise ApplyPatchError("end-of-file marker without a hunk")
            current.is_end_of_file = True
            idx += 1
            continue
        if line == "":
            if current is None or _is_between_hunk_blank(lines, idx):
                idx += 1
                continue
        if current is None:
            current = _Chunk(change_context=None)
            chunks.append(current)
        if line.startswith("+"):
            current.new_lines.append(line[1:])
        elif line.startswith("-"):
            current.old_lines.append(line[1:])
        elif line.startswith(" "):
            content = line[1:]
            current.old_lines.append(content)
            current.new_lines.append(content)
        elif line == "":
            current.old_lines.append("")
            current.new_lines.append("")
        else:
            raise ApplyPatchError(f"invalid diff line: {line!r}")
        idx += 1

    if not chunks:
        raise ApplyPatchError("patch has no hunks")
    return chunks


def _unwrap_update_body(lines: list[str]) -> list[str]:
    body: list[str] = []
    in_update = False
    saw_update = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("*** Move to:"):
            raise ApplyPatchError("file renames are not applied")
        if stripped.startswith("*** Add File:") or stripped.startswith("*** Delete File:"):
            raise ApplyPatchError("only updates to an existing file are applied")
        if stripped.startswith("*** Update File:"):
            if saw_update:
                raise ApplyPatchError("diff updates more than one file")
            saw_update = True
            in_update = True
            continue
        if stripped == "*** End Patch":
            break
        if stripped == "*** Begin Patch" or stripped.startswith("*** Environment ID:"):
            continue
        if stripped.startswith("*** ") and stripped != "*** End of File":
            raise ApplyPatchError(f"unsupported patch marker: {stripped}")
        if in_update:
            body.append(line)
    if not saw_update:
        raise ApplyPatchError("patch does not update a file")
    return body


def _norm_exact(value: str) -> str:
    return value


def _norm_rstrip(value: str) -> str:
    return value.rstrip()


def _norm_strip(value: str) -> str:
    return value.strip()


_NORMS = (_norm_exact, _norm_rstrip, _norm_strip)


def _seek_line_all(lines: list[str], needle: str, start: int) -> list[int]:
    for norm in _NORMS:
        target = norm(needle)
        matches = [
            index for index in range(start, len(lines)) if norm(lines[index]) == target
        ]
        if matches:
            return matches
    return []


def _at_eof(lines: list[str], end: int) -> bool:
    return end == len(lines) or all(not lines[index].strip() for index in range(end, len(lines)))


def _seek_sequence_all(
    lines: list[str], pattern: list[str], start: int, *, eof: bool
) -> list[int]:
    if start > len(lines):
        return []
    width = len(pattern)
    last = len(lines) - width
    for norm in _NORMS:
        wanted = [norm(line) for line in pattern]
        matches: list[int] = []
        for index in range(start, last + 1):
            if [norm(lines[index + offset]) for offset in range(width)] != wanted:
                continue
            if eof and not _at_eof(lines, index + width):
                continue
            matches.append(index)
        if matches:
            return matches
    return []
