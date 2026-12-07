from __future__ import annotations

import asyncio
import json
import re
import secrets as pysecrets
from pathlib import Path
from typing import Any

from app.ai.openrouter import OpenRouterClient
from app.review_studio.text_review import ReviewIssue, Severity, extract_json_issue_list


VISUAL_BATCH_TIMEOUT_SECONDS = 45.0


def _open_pdf_doc(pdf_path: Path) -> Any:
    """Open PDF document using pymupdf (with fitz fallback)."""
    try:
        import pymupdf  # type: ignore[import-not-found]

        return pymupdf.open(pdf_path)
    except Exception:
        pass
    try:
        import fitz  # type: ignore[import-not-found]

        return fitz.open(pdf_path)
    except Exception:
        return None


class VisualPageInspector:
    """Multi-modal visual inspector rasterizing PDF pages and detecting layout/typesetting defects."""

    def render_pdf_pages_to_png(
        self,
        pdf_path: Path,
        dpi: int = 110,
        max_pages: int = 40,
    ) -> list[tuple[int, bytes]]:
        """Rasterize compiled PDF pages in CPU memory to PNG bytes."""
        if not pdf_path.is_file():
            return []

        doc = _open_pdf_doc(pdf_path)
        if doc is None:
            # Fallback 1x1 valid PNG stub if fitz is unavailable
            png_header = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05"
                b"\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            return [(1, png_header)]

        rendered: list[tuple[int, bytes]] = []
        try:
            page_count = len(doc)
            for idx in range(min(page_count, max_pages)):
                page = doc[idx]
                pix = page.get_pixmap(dpi=dpi)
                png_bytes = pix.tobytes("png")
                rendered.append((idx + 1, png_bytes))
        finally:
            if hasattr(doc, "close"):
                doc.close()

        return rendered

    async def inspect_pages(
        self,
        pdf_path: Path,
        vision_model: str,
        openrouter: OpenRouterClient,
        session_id: str | None = None,
        pages_per_batch: int = 8,
    ) -> list[ReviewIssue]:
        """Send rasterized PDF page PNGs in parallel batches to vision model to detect layout defects."""
        rendered_pages = await asyncio.to_thread(self.render_pdf_pages_to_png, pdf_path)
        if not rendered_pages:
            return []

        total_pages = len(rendered_pages)
        batch_size = max(1, pages_per_batch)
        batches = [
            rendered_pages[start_idx : start_idx + batch_size]
            for start_idx in range(0, total_pages, batch_size)
        ]
        sem = asyncio.Semaphore(5)

        async def _inspect_batch(batch: list[tuple[int, bytes]]) -> list[ReviewIssue]:
            batch_first_page = batch[0][0]
            batch_last_page = batch[-1][0]
            png_images = [img for _, img in batch]
            page_scope = (
                f"page {batch_first_page} of {total_pages}"
                if batch_first_page == batch_last_page
                else f"pages {batch_first_page}-{batch_last_page} of {total_pages}"
            )

            prompt_messages = [
                {
                    "role": "user",
                    "content": (
                        f"You are inspecting {page_scope} of a compiled academic LaTeX paper.\n"
                        "Inspect the attached rendered page images (in page order) for any visual, typesetting, and layout defects:\n"
                        "1. Overflowing equations (Overfull \\hbox protruding into margins or two-column gutters)\n"
                        "2. Clipped figures or charts extending beyond margins\n"
                        "3. Misplaced floats (figures or tables that floated past a section heading into a later unrelated section, or far from where they are referenced; suggest \\FloatBarrier from placeins or [H] from float)\n"
                        "4. Cramped or misaligned tables with overlapping column text\n"
                        "5. Tiny or unreadable axis labels, diagram text, and chart legends\n"
                        "6. Widows, orphans, or awkward large whitespace gaps caused by floats\n\n"
                        "Output ONLY a valid JSON array of issue objects with this schema:\n"
                        "[\n"
                        "  {\n"
                        '    "severity": "major" | "minor" | "nit",\n'
                        f'    "page_number": {batch_first_page},\n'
                        '    "title": "Short title",\n'
                        '    "critique": "Detailed description of the layout defect",\n'
                        '    "suggested_fix": "Targeted LaTeX fix (e.g. \\FloatBarrier, [H], multline, resizebox)"\n'
                        "  }\n"
                        "]\n"
                        "No markdown backticks or surrounding text outside the JSON array."
                    ),
                }
            ]

            async with sem:
                try:
                    completion = await asyncio.wait_for(
                        openrouter.complete(
                            model=vision_model,
                            messages=prompt_messages,
                            vision_images=png_images,
                            max_tokens=4096,
                            session_id=session_id,
                        ),
                        timeout=VISUAL_BATCH_TIMEOUT_SECONDS,
                    )
                except asyncio.TimeoutError as exc:
                    raise TimeoutError(
                        f"Visual batch ({page_scope}) timed out after {int(VISUAL_BATCH_TIMEOUT_SECONDS)}s"
                    ) from exc

            parsed = extract_json_issue_list(completion.content)

            batch_issues: list[ReviewIssue] = []
            for item in parsed:
                raw_severity = str(item.get("severity") or "minor").lower()
                sev: Severity = (
                    "major"
                    if raw_severity == "major"
                    else ("nit" if raw_severity == "nit" else "minor")
                )

                raw_page = item.get("page_number")
                page_num = batch_first_page
                if isinstance(raw_page, (int, float)):
                    page_num = int(raw_page)

                if page_num < 1:
                    page_num = 1
                elif page_num > total_pages:
                    page_num = total_pages

                batch_issues.append(
                    ReviewIssue(
                        issue_id=f"iss_{pysecrets.token_hex(6)}",
                        reviewer_persona="visual_layout_inspector",
                        model=vision_model,
                        severity=sev,
                        file_path="",
                        line_number=None,
                        page_number=page_num,
                        quoted_anchor="",
                        title=str(item.get("title") or "Visual Layout Defect").strip(),
                        critique=str(item.get("critique") or "").strip(),
                        suggested_fix=(
                            str(item.get("suggested_fix")).strip()
                            if item.get("suggested_fix")
                            else None
                        ),
                    )
                )
            return batch_issues

        results = await asyncio.gather(*(_inspect_batch(b) for b in batches), return_exceptions=True)
        issues: list[ReviewIssue] = []
        errors: list[Exception] = []
        for res in results:
            if isinstance(res, Exception):
                errors.append(res)
            else:
                issues.extend(res)
        if errors and not issues and len(errors) == len(batches):
            raise errors[0]
        return issues
