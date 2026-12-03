from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
import secrets as pysecrets
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.ai.apply_patch import _normalize_rel_path
from app.ai.chat_service import ProposedHunk
from app.ai.edit_anchoring import (
    _FENCE_SCAN_CLOSE_RE,
    _FENCE_SCAN_OPEN_RE,
    extract_fenced_blocks,
)
from app.ai.openrouter import OpenRouterClient, OpenRouterError
from app.ai.output_contracts import (
    EXPLAIN_MATH_CONTRACT,
    QUICK_EDIT_CONTRACT,
    compose_system_prompt,
)
from app.ai.prompts import PromptsManager
from app.config import AppSettings
from app.db import DatabaseManager
from app.grounding.citation_verifier import BibEntry, extract_cite_keys, verify_citations
from app.grounding.overlap_checker import (
    check_copy_overlap,
    extract_claim_evidence,
)
from app.grounding.pdf_indexer import IndexedPdfChunk, scan_for_prompt_injection
from app.grounding.scholarly_client import wrap_untrusted_excerpt
from app.integrity.classifier import classify_hunk, classify_turn
from app.integrity.prompts import build_integrity_overlay
from app.projects.service import validate_project_rel_path

logger = logging.getLogger(__name__)

QuickActionType = Literal["tighten", "verify_claim", "formal_tone", "explain_math"]

_EXCERPT_TAG_RE = re.compile(r"</?\s*untrusted_source_excerpt\b[^>]*>", re.IGNORECASE)


@dataclass
class QuickActionResult:
    action: QuickActionType
    hunk: ProposedHunk | None = None
    explanation: str | None = None
    claim_evidence: list[dict[str, Any]] = field(default_factory=list)
    injection_warning: bool = False
    warning_message: str | None = None
    integrity: dict[str, Any] | None = None


def _is_single_outer_fence(lines: list[str]) -> bool:
    if len(lines) < 2:
        return False
    open_m = _FENCE_SCAN_OPEN_RE.match(lines[0])
    close_m = _FENCE_SCAN_CLOSE_RE.match(lines[-1])
    if open_m is None or close_m is None:
        return False
    open_len = len(open_m.group(1))
    if len(close_m.group(1)) < open_len:
        return False
    saw_inner_close = False
    for line in lines[1:-1]:
        inner_close = _FENCE_SCAN_CLOSE_RE.match(line)
        if inner_close is not None and len(inner_close.group(1)) >= open_len:
            saw_inner_close = True
            continue
        if saw_inner_close and _FENCE_SCAN_OPEN_RE.match(line) is not None:
            return False
    return True


def _strip_markdown_fences(content: str) -> str:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    trimmed_eol = normalized.strip("\n")
    if not trimmed_eol:
        return ""
    lines = trimmed_eol.split("\n")
    if _is_single_outer_fence(lines):
        return "\n".join(lines[1:-1]).strip("\n")
    fenced = extract_fenced_blocks(trimmed_eol)
    if fenced:
        parts = [body.strip("\n") for _lang, body in fenced if body.strip()]
        return "\n\n".join(parts) if parts else ""
    return trimmed_eol


def _compute_file_etag(file_path: Path) -> str:
    try:
        if not file_path.is_file():
            return ""
        return hashlib.sha256(file_path.read_bytes()).hexdigest()
    except OSError as exc:
        logger.warning("Failed to compute ETag for %s: %s", file_path, exc)
        return ""


def _load_overlap_corpus(
    db: DatabaseManager | None,
    project_id: str,
    bib_entries: dict[str, BibEntry] | None,
) -> tuple[list[IndexedPdfChunk], list[dict[str, Any]]]:
    corpus_chunks: list[IndexedPdfChunk] = []
    abstracts: list[dict[str, Any]] = []
    if db is not None:
        try:
            with contextlib.closing(db.get_connection()) as conn:
                rows = conn.execute(
                    "SELECT doc_id, cite_key, page_number, text, injection_flagged "
                    "FROM pdf_chunks WHERE project_id = ? AND injection_flagged = 0",
                    (project_id,),
                ).fetchall()
                for r in rows:
                    corpus_chunks.append(
                        IndexedPdfChunk(
                            doc_id=r["doc_id"],
                            cite_key=r["cite_key"],
                            page_number=r["page_number"],
                            text=r["text"],
                            injection_flagged=bool(r["injection_flagged"]),
                            injection_matches=[],
                        )
                    )
                cand_rows = conn.execute(
                    "SELECT candidate_id, cite_key, abstract "
                    "FROM candidate_sources WHERE project_id = ? AND abstract IS NOT NULL",
                    (project_id,),
                ).fetchall()
                for cr in cand_rows:
                    abstracts.append({
                        "cite_key": cr["cite_key"],
                        "doc_id": cr["candidate_id"],
                        "abstract": cr["abstract"],
                    })
        except sqlite3.Error as exc:
            logger.warning(
                "Error querying pdf_chunks or candidate_sources in quick action for %s: %s",
                project_id,
                exc,
            )

    if bib_entries:
        for k, entry in bib_entries.items():
            if entry.abstract:
                abstracts.append({
                    "cite_key": k,
                    "doc_id": f"bib_{k}",
                    "abstract": entry.abstract,
                })
    return corpus_chunks, abstracts


def _delimit_untrusted_text(text: str) -> str:
    cleaned = _EXCERPT_TAG_RE.sub("", text or "")
    return wrap_untrusted_excerpt(f"\n{cleaned}\n")


def _validate_completion_output(res: Any, *, truncated_noun: str, empty_noun: str) -> str:
    if res.finish_reason == "length":
        raise OpenRouterError(
            f"Model output was truncated before completing the {truncated_noun}."
        )
    if res.finish_reason == "content_filter":
        raise OpenRouterError("Model output was blocked by the content filter.")
    content = str(res.content or "")
    if not content.strip():
        raise OpenRouterError(f"Model returned an empty {empty_noun}.")
    return content


async def run_selection_quick_action(
    project_id: str,
    project_dir: Path,
    file_path: str,
    start_line: int,
    end_line: int,
    selected_text: str,
    action: QuickActionType,
    model: str = "anthropic/claude-3.7-sonnet",
    openrouter: OpenRouterClient | None = None,
    db: DatabaseManager | None = None,
    settings: AppSettings | None = None,
    bib_entries: dict[str, BibEntry] | None = None,
    staged_keys: set[str] | None = None,
    prompts_manager: PromptsManager | None = None,
    academic_integrity_mode: bool = False,
    editor_etag: str | None = None,
) -> QuickActionResult:
    """Executes an inline academic quick action (tighten, formal tone, verify claim, explain math)."""
    if not selected_text or not selected_text.strip():
        raise ValueError("selected_text must not be empty.")
    if start_line < 1 or end_line < start_line:
        raise ValueError("Invalid line span: start_line must be >= 1 and end_line >= start_line.")
    project_dir = Path(project_dir).resolve()
    norm_file_path = _normalize_rel_path(file_path)
    if not norm_file_path:
        raise PermissionError(f"Invalid file_path: {file_path!r}")
    full_path = validate_project_rel_path(project_dir, norm_file_path)
    if editor_etag is not None and editor_etag.strip():
        base_etag = editor_etag.strip()
    else:
        base_etag = await asyncio.to_thread(_compute_file_etag, full_path)

    # Scan raw selection before sanitizing inner delimiter tags so tag-injection attempts are flagged.
    inj_matches = scan_for_prompt_injection(selected_text)
    injection_warning = len(inj_matches) > 0
    safe_selected_text = _EXCERPT_TAG_RE.sub("", selected_text)

    delimited_text = (
        wrap_untrusted_excerpt(f"\n{safe_selected_text}\n")
        if injection_warning
        else safe_selected_text
    )

    if action in ("tighten", "formal_tone"):
        if openrouter is None:
            raise RuntimeError("OpenRouter client is required for text editing actions.")

        if prompts_manager is None:
            raise RuntimeError("PromptsManager is required for text editing actions.")

        profile = await asyncio.to_thread(prompts_manager.get_profile, action)
        system_prompt = compose_system_prompt(profile.system_prompt, QUICK_EDIT_CONTRACT)
        if academic_integrity_mode:
            overlay = build_integrity_overlay(profile.role)
            if overlay:
                system_prompt = f"{system_prompt}\n\n{overlay}"
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Please revise this LaTeX passage:\n\n{delimited_text}",
            },
        ]

        res = await openrouter.complete(model=model, messages=messages, max_tokens=8192)
        raw_content = _validate_completion_output(
            res, truncated_noun="revision", empty_noun="revision"
        )
        replacement_text = _strip_markdown_fences(raw_content)
        if not replacement_text.strip():
            raise OpenRouterError("Model returned an empty revision.")
        if selected_text.endswith(("\n", "\r\n")) and not replacement_text.endswith("\n"):
            replacement_text += "\n"

        # Verify citations
        verification = verify_citations(
            replacement_text,
            bib_entries=bib_entries or {},
            staged_keys=staged_keys or set(),
        )
        all_cite_keys = extract_cite_keys(replacement_text)

        corpus_chunks, abstracts = await asyncio.to_thread(
            _load_overlap_corpus, db, project_id, bib_entries
        )

        overlap_matches = check_copy_overlap(
            generated_text=replacement_text,
            corpus_chunks=corpus_chunks,
            candidate_and_bib_abstracts=abstracts,
            settings=settings,
        )

        overlap_warnings = [
            {
                "matched_text": m.matched_text,
                "word_count": m.word_count,
                "cite_key": m.cite_key,
                "doc_id": m.doc_id,
                "page_number": m.page_number,
            }
            for m in overlap_matches
        ]

        integrity_dict: dict[str, Any] | None = None
        if academic_integrity_mode:
            assessment = classify_hunk(
                profile_id=action,
                original_text=selected_text,
                replacement_text=replacement_text,
                cite_keys=all_cite_keys,
                unknown_cite_keys=verification.unknown_keys,
                overlap_warnings=overlap_warnings,
            )
            integrity_dict = assessment.to_dict()

        hunk = ProposedHunk(
            hunk_id=f"hunk_{pysecrets.token_hex(8)}",
            file_path=norm_file_path,
            base_etag=base_etag,
            start_line=start_line,
            end_line=end_line,
            original_text=selected_text,
            replacement_text=replacement_text,
            cite_keys=all_cite_keys,
            unknown_cite_keys=verification.unknown_keys,
            overlap_warnings=overlap_warnings,
            injection_warning=injection_warning,
            integrity=integrity_dict,
        )

        return QuickActionResult(
            action=action,
            hunk=hunk,
            injection_warning=injection_warning,
            integrity=integrity_dict,
        )

    elif action == "verify_claim":
        evidence_dicts: list[dict[str, Any]] = []
        any_flagged = injection_warning

        if db is not None:
            evidences = await asyncio.to_thread(
                extract_claim_evidence, selected_text, project_id=project_id, db=db
            )
            for ev in evidences:
                if ev.injection_warning:
                    any_flagged = True
                safe_snippet = _delimit_untrusted_text(ev.snippet)
                evidence_dicts.append({
                    "claim_text": ev.claim_text,
                    "cite_key": ev.cite_key,
                    "grounding_tier": ev.grounding_tier,
                    "snippet": safe_snippet,
                    "page_number": ev.page_number,
                    "injection_warning": ev.injection_warning,
                })

        return QuickActionResult(
            action="verify_claim",
            claim_evidence=evidence_dicts,
            injection_warning=any_flagged,
        )

    elif action == "explain_math":
        if openrouter is None:
            raise RuntimeError("OpenRouter client is required for math explanation.")

        if prompts_manager is None:
            raise RuntimeError("PromptsManager is required for math explanation.")

        explain_profile = await asyncio.to_thread(prompts_manager.get_profile, "explain_math")
        system_prompt = compose_system_prompt(
            explain_profile.system_prompt, EXPLAIN_MATH_CONTRACT
        )
        if academic_integrity_mode:
            overlay = build_integrity_overlay(explain_profile.role)
            if overlay:
                system_prompt = f"{system_prompt}\n\n{overlay}"
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Please explain this LaTeX mathematics:\n\n{delimited_text}",
            },
        ]

        res = await openrouter.complete(model=model, messages=messages, max_tokens=8192)
        explanation = _validate_completion_output(
            res, truncated_noun="explanation", empty_noun="explanation"
        )
        integrity_dict: dict[str, Any] | None = None
        if academic_integrity_mode:
            assessment = classify_turn(
                profile_id="explain_math",
                user_prompt=selected_text,
                reply=explanation,
                selection_text=selected_text,
            )
            integrity_dict = assessment.to_dict()
        return QuickActionResult(
            action="explain_math",
            explanation=explanation,
            injection_warning=injection_warning,
            integrity=integrity_dict,
        )

    raise ValueError(f"Unknown quick action: {action}")
