import { Facet, StateEffect, StateField, Transaction } from "@codemirror/state";
import { Decoration, EditorView, WidgetType } from "@codemirror/view";

export interface OverlapWarningItem {
  matched_text?: string;
  word_count?: number;
  cite_key?: string | null;
  page_number?: number | null;
}

export interface ClaimEvidenceItem {
  claim_text?: string;
  cite_key?: string;
  grounding_tier?: "full_text_pdf" | "abstract_only";
  snippet?: string;
  page_number?: number | null;
}

export interface IntegrityFlagsItem {
  has_citations?: boolean;
  has_unknown_citations?: boolean;
  has_overlap_warnings?: boolean;
  substantive_prose?: boolean;
  proportionality_nudge?: boolean;
}

export interface IntegrityAssessmentItem {
  tier: 1 | 2 | 3;
  category: string;
  reasons: string[];
  flags: IntegrityFlagsItem;
  suggested_purpose: string;
  section_hint?: string;
}

export interface ProposedHunkItem {
  hunk_id: string;
  file_path: string;
  base_etag: string;
  start_line: number;
  end_line: number;
  original_text: string;
  replacement_text: string;
  cite_keys: string[];
  unknown_cite_keys: string[];
  overlap_warnings: OverlapWarningItem[];
  claim_evidence: ClaimEvidenceItem[];
  injection_warning: boolean;
  integrity?: IntegrityAssessmentItem | null;
  source_surface?: "chat" | "quick_action" | "review_studio" | "manual";
  model_id?: string;
  model_display_name?: string;
  provider?: string;
}

export const setDiffHunksEffect = StateEffect.define<ProposedHunkItem[]>();
export const removeDiffHunkEffect = StateEffect.define<string>();

export const diffHunksField = StateField.define<ProposedHunkItem[]>({
  create() {
    return [];
  },
  update(hunks: ProposedHunkItem[], tr: Transaction) {
    let next = hunks;
    for (const effect of tr.effects || []) {
      if (effect.is(setDiffHunksEffect)) {
        next = Array.isArray(effect.value) ? [...effect.value] : [];
      } else if (effect.is(removeDiffHunkEffect)) {
        const targetId = String(effect.value);
        next = next.filter((h) => h.hunk_id !== targetId);
      }
    }
    return next;
  },
});

export function normalizeLineEndings(text: string): string {
  return text.replace(/\r\n/g, "\n");
}

export function normalizeFilePath(path: string): string {
  return path
    .replace(/\\/g, "/")
    .split("/")
    .filter((seg) => seg !== "" && seg !== ".")
    .join("/");
}

export function encodeProjectFileUrl(projectId: string, filePath: string): string {
  const normalized = normalizeFilePath(filePath);
  const encodedPath = normalized
    ? normalized
        .split("/")
        .map((seg) => encodeURIComponent(seg))
        .join("/")
    : "";
  return `/api/projects/${encodeURIComponent(projectId)}/files/${encodedPath}`;
}

export function resolveCsrfToken(explicit?: string | null): string {
  if (explicit) return explicit;
  if (typeof localStorage !== "undefined") {
    return localStorage.getItem("lemma_csrf_token") || "";
  }
  return "";
}

export function createFetchTimeout(
  timeoutMs = 30000,
  externalSignal?: AbortSignal
): { signal: AbortSignal | undefined; cleanup: () => void } {
  if (typeof AbortController === "undefined") {
    return { signal: externalSignal, cleanup: () => {} };
  }
  const controller = new AbortController();
  let onExternalAbort: (() => void) | null = null;
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      onExternalAbort = () => controller.abort();
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const timer =
    timeoutMs > 0
      ? setTimeout(() => {
          controller.abort();
        }, timeoutMs)
      : null;
  return {
    signal: controller.signal,
    cleanup: () => {
      if (timer !== null) clearTimeout(timer);
      if (externalSignal && onExternalAbort) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    },
  };
}

export async function readHttpErrorDetail(
  res: Response,
  fallback: string
): Promise<string> {
  try {
    const data = await res.json();
    if (data && typeof data.detail === "string" && data.detail) {
      return data.detail;
    }
  } catch (err) {
    console.warn("Failed to parse JSON error response body:", err);
  }
  return `${fallback} (HTTP ${res.status})`;
}

export function recordBoundedId(
  set: Set<string>,
  id: string,
  limit = 500
): void {
  if (set.has(id)) {
    set.delete(id);
  }
  set.add(id);
  while (set.size > limit) {
    const oldest = set.values().next().value;
    if (oldest === undefined) break;
    set.delete(oldest);
  }
}

export interface HunkAnchorResolution {
  found: boolean;
  from: number;
  to: number;
  startLine: number;
  endLine: number;
  reanchored: boolean;
}

function buildNormToRawMapper(rawDoc: string, normDoc: string): (normIdx: number) => number {
  if (rawDoc === normDoc) {
    return (idx: number) => idx;
  }
  const map = new Array<number>(normDoc.length + 1);
  let r = 0;
  let n = 0;
  while (r < rawDoc.length && n <= normDoc.length) {
    map[n] = r;
    if (rawDoc[r] === "\r" && rawDoc[r + 1] === "\n") {
      r += 2;
    } else {
      r += 1;
    }
    n += 1;
  }
  map[normDoc.length] = rawDoc.length;
  return (idx: number) => map[Math.max(0, Math.min(normDoc.length, idx))];
}

function countNewlines(text: string): number {
  let count = 0;
  for (let i = 0; i < text.length; i++) {
    if (text[i] === "\n") count += 1;
  }
  return count;
}

function isWordChar(ch: string | undefined): boolean {
  return ch !== undefined && /[A-Za-z0-9_]/.test(ch);
}

function isBoundarySafeSubstring(
  haystack: string,
  idx: number,
  needle: string
): boolean {
  if (needle.length === 0) return true;
  if (isWordChar(needle[0]) && idx > 0 && isWordChar(haystack[idx - 1])) {
    return false;
  }
  const endIdx = idx + needle.length;
  if (
    isWordChar(needle[needle.length - 1]) &&
    endIdx < haystack.length &&
    isWordChar(haystack[endIdx])
  ) {
    return false;
  }
  return true;
}

function findUniqueSubstringInSpan(
  haystack: string,
  needle: string,
  allowUnsafeBoundaryFallback: boolean
): number {
  let boundaryHit = -1;
  let boundaryCount = 0;
  let firstRawHit = -1;
  let rawCount = 0;
  let searchFrom = 0;

  while (searchFrom <= haystack.length - needle.length) {
    const idx = haystack.indexOf(needle, searchFrom);
    if (idx === -1) break;
    if (rawCount === 0) firstRawHit = idx;
    rawCount += 1;
    if (isBoundarySafeSubstring(haystack, idx, needle)) {
      if (boundaryCount === 0) boundaryHit = idx;
      boundaryCount += 1;
      if (boundaryCount > 1) return -1;
    }
    searchFrom = idx + 1;
  }

  if (boundaryCount === 1) return boundaryHit;
  if (boundaryCount === 0 && allowUnsafeBoundaryFallback && rawCount === 1) {
    return firstRawHit;
  }
  return -1;
}

function findUniqueNearestMatch(
  normDoc: string,
  normOrig: string,
  targetStartLine: number,
  requireLineBoundary: boolean
): { index: number; startLine: number } | null {
  let bestIndex = -1;
  let bestLine = 1;
  let minDistance = Infinity;
  let tieCount = 0;
  let cursor = 0;
  let currentLine = 1;
  let searchStart = 0;

  while (searchStart <= normDoc.length - normOrig.length) {
    const matchIndex = normDoc.indexOf(normOrig, searchStart);
    if (matchIndex === -1) break;

    while (cursor < matchIndex) {
      const nl = normDoc.indexOf("\n", cursor);
      if (nl === -1 || nl >= matchIndex) break;
      currentLine += 1;
      cursor = nl + 1;
    }
    cursor = matchIndex;

    const endIdx = matchIndex + normOrig.length;
    const atLineBoundary =
      (matchIndex === 0 || normDoc[matchIndex - 1] === "\n") &&
      (endIdx === normDoc.length ||
        normDoc[endIdx] === "\n" ||
        normOrig.endsWith("\n"));
    const matchesConstraints = requireLineBoundary
      ? atLineBoundary
      : isBoundarySafeSubstring(normDoc, matchIndex, normOrig);

    if (matchesConstraints) {
      const dist = Math.abs(currentLine - targetStartLine);
      if (dist < minDistance) {
        minDistance = dist;
        bestIndex = matchIndex;
        bestLine = currentLine;
        tieCount = 1;
      } else if (dist === minDistance) {
        tieCount += 1;
      }
    }
    searchStart = matchIndex + 1;
  }

  if (bestIndex === -1 || tieCount !== 1) return null;
  return { index: bestIndex, startLine: bestLine };
}

export function resolveHunkAnchor(
  docText: string,
  hunk: ProposedHunkItem
): HunkAnchorResolution {
  const normDoc = normalizeLineEndings(docText);
  const normOrig = normalizeLineEndings(hunk.original_text);
  const mapOffset = buildNormToRawMapper(docText, normDoc);
  const lines = normDoc.split("\n");
  const rawStartLine = Number.isFinite(hunk.start_line)
    ? Math.floor(hunk.start_line)
    : 1;
  const rawEndLine = Number.isFinite(hunk.end_line)
    ? Math.floor(hunk.end_line)
    : rawStartLine;

  if (normOrig === "") {
    if (normDoc === "") {
      return {
        found: true,
        from: 0,
        to: 0,
        startLine: 1,
        endLine: 1,
        reanchored: false,
      };
    }
    const clampedIdx = Math.max(0, Math.min(lines.length, rawStartLine - 1));
    let from = 0;
    if (clampedIdx >= lines.length) {
      from = normDoc.length;
      const anchoredLine = lines.length;
      return {
        found: true,
        from: mapOffset(from),
        to: mapOffset(from),
        startLine: anchoredLine,
        endLine: anchoredLine,
        reanchored: anchoredLine !== rawStartLine,
      };
    }
    for (let i = 0; i < clampedIdx; i++) {
      from += lines[i].length + 1;
    }
    const anchoredLine = clampedIdx + 1;
    return {
      found: true,
      from: mapOffset(from),
      to: mapOffset(from),
      startLine: anchoredLine,
      endLine: anchoredLine,
      reanchored: anchoredLine !== rawStartLine,
    };
  }

  // 1 & 2. Check [start_line .. end_line] in the current buffer first.
  if (rawStartLine >= 1 && rawStartLine <= lines.length) {
    const sIdx = rawStartLine - 1;
    const eIdx = Math.min(lines.length - 1, Math.max(sIdx, rawEndLine - 1));
    let lineStartOffset = 0;
    for (let i = 0; i < sIdx; i++) {
      lineStartOffset += lines[i].length + 1;
    }
    const sliceAtOriginalLines = lines.slice(sIdx, eIdx + 1).join("\n");

    if (sliceAtOriginalLines === normOrig) {
      const from = lineStartOffset;
      const to = from + sliceAtOriginalLines.length;
      return {
        found: true,
        from: mapOffset(from),
        to: mapOffset(to),
        startLine: sIdx + 1,
        endLine: eIdx + 1,
        reanchored: false,
      };
    }

    const sliceEndOffset = lineStartOffset + sliceAtOriginalLines.length;
    if (
      normOrig.endsWith("\n") &&
      sliceEndOffset < normDoc.length &&
      `${sliceAtOriginalLines}\n` === normOrig
    ) {
      return {
        found: true,
        from: mapOffset(lineStartOffset),
        to: mapOffset(sliceEndOffset + 1),
        startLine: sIdx + 1,
        endLine: eIdx + 1,
        reanchored: false,
      };
    }

    // Partial-line / multi-line selection match: scan boundary-safe occurrences so mid-word hits (e.g. "foo" in "foobar") do not mask a unique hit.
    const matchedIdx = findUniqueSubstringInSpan(
      sliceAtOriginalLines,
      normOrig,
      hunk.source_surface === "quick_action"
    );
    if (matchedIdx !== -1) {
      const from = lineStartOffset + matchedIdx;
      const to = from + normOrig.length;
      const startLine =
        sIdx + 1 + countNewlines(sliceAtOriginalLines.slice(0, matchedIdx));
      const trimmedForSpan = normOrig.endsWith("\n")
        ? normOrig.slice(0, -1)
        : normOrig;
      const endLine = startLine + countNewlines(trimmedForSpan);
      return {
        found: true,
        from: mapOffset(from),
        to: mapOffset(to),
        startLine,
        endLine,
        reanchored: false,
      };
    }
  }

  // 3. Whole-doc re-anchoring: require line boundaries for line-based snippets and reject ambiguous ties.
  let match = findUniqueNearestMatch(normDoc, normOrig, rawStartLine, true);
  if (!match && hunk.source_surface === "quick_action") {
    match = findUniqueNearestMatch(normDoc, normOrig, rawStartLine, false);
  }
  if (match) {
    const trimmedForSpan = normOrig.endsWith("\n")
      ? normOrig.slice(0, -1)
      : normOrig;
    const newStartLine = match.startLine;
    const newEndLine = newStartLine + countNewlines(trimmedForSpan);
    return {
      found: true,
      from: mapOffset(match.index),
      to: mapOffset(match.index + normOrig.length),
      startLine: newStartLine,
      endLine: newEndLine,
      reanchored: newStartLine !== rawStartLine,
    };
  }

  return {
    found: false,
    from: 0,
    to: 0,
    startLine: hunk.start_line,
    endLine: hunk.end_line,
    reanchored: false,
  };
}

export function applyCitationSelectionAndRemapping(
  replacementText: string,
  rejectedCiteKeys: string[] = [],
  keyRemapping: Record<string, string> = {}
): string {
  const rejectedSet = new Set(rejectedCiteKeys);
  const citeCmdRegex =
    /(\\[a-zA-Z]*cite[a-zA-Z]*\*?(?:\s*\[[^\]]*\])*)\{([^}]+)\}/gi;

  return replacementText.replace(
    citeCmdRegex,
    (_fullMatch: string, prefix: string, keysStr: string) => {
      const rawKeys = keysStr
        .split(",")
        .map((k: string) => k.trim())
        .filter(Boolean);
      const surviving = rawKeys
        .filter((k: string) => !rejectedSet.has(k))
        .map((k: string) => keyRemapping[k] || k);
      if (surviving.length === 0) {
        return "";
      }
      return `${prefix}{${surviving.join(", ")}}`;
    }
  );
}

export interface HunkAcceptChoice {
  allowUnknownCitations: boolean;
  rejectedCiteKeys: string[];
}

export interface DiffHunkActions {
  // Resolves to an error message when the edit was not applied.
  onAccept?: (
    view: EditorView,
    hunk: ProposedHunkItem,
    choice: HunkAcceptChoice
  ) => Promise<string | null>;
  onReject?: (view: EditorView, hunk: ProposedHunkItem) => void;
}

export const diffHunkActions = Facet.define<DiffHunkActions, DiffHunkActions>({
  combine: (values) => values[0] ?? {},
});

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  text?: string
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

interface HunkBadgeSpec {
  className: string;
  text: string;
}

function buildHunkBadges(hunk: ProposedHunkItem): HunkBadgeSpec[] {
  const badges: HunkBadgeSpec[] = [];
  if (hunk.unknown_cite_keys && hunk.unknown_cite_keys.length > 0) {
    badges.push({
      className: "lemma-badge-danger",
      text: `Unknown Citation Key(s): ${hunk.unknown_cite_keys.join(", ")}`,
    });
  }
  if (hunk.overlap_warnings && hunk.overlap_warnings.length > 0) {
    badges.push({
      className: "lemma-badge-warning",
      text: `Copy-overlap check: ${hunk.overlap_warnings.length} verbatim overlap warning(s)`,
    });
  }
  if (hunk.injection_warning) {
    badges.push({
      className: "lemma-badge-danger",
      text: "Prompt-Injection Warning: Untrusted source excerpt contained instruction-override pattern",
    });
  }
  const integrity = hunk.integrity;
  if (integrity && integrity.tier >= 2) {
    if (integrity.flags?.has_citations || integrity.tier === 3) {
      badges.push({
        className: "lemma-badge-warning",
        text: "Compliance Check (Tier 3): Verify all citations and factual claims against primary sources before compiling.",
      });
    }
    if (integrity.flags?.substantive_prose || integrity.tier === 2) {
      badges.push({
        className: "lemma-badge-warning",
        text: "Disclosure Notice (Tier 2): Substantive content/phrasing change — will auto-log to AI Usage Appendix on accept.",
      });
    }
    if (integrity.flags?.proportionality_nudge) {
      badges.push({
        className: "lemma-badge-warning",
        text: "Proportionality Check: Large generated passage — review critically and ensure human authorship.",
      });
    }
  }
  return badges;
}

export class InlineDiffHunkWidget extends WidgetType {
  hunk: ProposedHunkItem;
  overrideUnknownCitations: boolean;
  anchored: boolean;

  constructor(hunk: ProposedHunkItem, overrideUnknownCitations = false, anchored = true) {
    super();
    this.hunk = hunk;
    this.overrideUnknownCitations = overrideUnknownCitations;
    this.anchored = anchored;
  }

  eq(other: WidgetType): boolean {
    if (!(other instanceof InlineDiffHunkWidget)) return false;
    return (
      other.hunk.hunk_id === this.hunk.hunk_id &&
      other.overrideUnknownCitations === this.overrideUnknownCitations &&
      other.anchored === this.anchored &&
      other.hunk.start_line === this.hunk.start_line &&
      other.hunk.end_line === this.hunk.end_line &&
      other.hunk.original_text === this.hunk.original_text &&
      other.hunk.replacement_text === this.hunk.replacement_text &&
      JSON.stringify(other.hunk.integrity ?? null) === JSON.stringify(this.hunk.integrity ?? null)
    );
  }

  ignoreEvent(): boolean {
    return true;
  }

  toDOM(view?: EditorView): HTMLElement {
    const badgeSpecs = buildHunkBadges(this.hunk);
    const badges = badgeSpecs.map((b) => b.text);

    const citationCheckboxes =
      this.hunk.cite_keys && this.hunk.cite_keys.length > 1
        ? this.hunk.cite_keys.map((key) => ({
            citeKey: key,
            checked: !this.hunk.unknown_cite_keys.includes(key),
          }))
        : [];

    const acceptBlocked =
      this.hunk.unknown_cite_keys.length > 0 && !this.overrideUnknownCitations;

    const textParts = [
      `Hunk ${this.hunk.hunk_id} (${this.hunk.file_path}:${this.hunk.start_line}-${this.hunk.end_line})`,
      `- ${this.hunk.original_text}`,
      `+ ${this.hunk.replacement_text}`,
      ...badges,
      ...citationCheckboxes.map((c) => `[${c.checked ? "x" : " "}] \\cite{${c.citeKey}}`),
      acceptBlocked ? "[Accept Blocked: Unknown Citation]" : "[Accept]",
      "[Reject]",
    ];

    if (typeof document !== "undefined" && typeof document.createElement === "function") {
      return this.buildCard(view, badgeSpecs, citationCheckboxes, acceptBlocked);
    }

    // Fallback for node test environments where document might be mock-provided
    const mockNode: any = {
      tagName: "DIV",
      className: "lemma-cm-inline-diff-widget",
      hunkId: this.hunk.hunk_id,
      deletedStyle: { backgroundColor: "#3f1d24", color: "#f8b4b4" },
      addedStyle: { backgroundColor: "#143828", color: "#a7f3d0" },
      badges,
      citationCheckboxes,
      acceptBlocked,
      textContent: textParts.join("\n"),
    };
    return mockNode as HTMLElement;
  }

  private buildCard(
    view: EditorView | undefined,
    badgeSpecs: HunkBadgeSpec[],
    citationCheckboxes: Array<{ citeKey: string; checked: boolean }>,
    acceptBlocked: boolean
  ): HTMLElement {
    const hunk = this.hunk;
    const card = el("div", "lemma-cm-diff-card");
    card.setAttribute("data-hunk-id", hunk.hunk_id);
    (card as any).acceptBlocked = acceptBlocked;

    const header = el("div", "lemma-cm-diff-header");
    const titleBlock = el("div", "lemma-cm-diff-title-block");
    titleBlock.appendChild(el("span", "lemma-cm-diff-title", "Proposed edit"));
    const lineRange =
      hunk.start_line === hunk.end_line
        ? `line ${hunk.start_line}`
        : `lines ${hunk.start_line}–${hunk.end_line}`;
    titleBlock.appendChild(
      el(
        "span",
        "lemma-cm-diff-meta",
        this.anchored ? `${hunk.file_path} · ${lineRange}` : `${hunk.file_path} · original text not found`
      )
    );
    // Actions come first: the card is as wide as the longest line, so its right end can be scrolled out of view.
    const actions = el("div", "lemma-cm-diff-actions");
    const acceptBtn = el("button", "lemma-btn lemma-btn-primary lemma-btn-xs", "Accept");
    acceptBtn.type = "button";
    acceptBtn.setAttribute("aria-label", "Accept proposed edit");
    const rejectBtn = el("button", "lemma-btn lemma-btn-secondary lemma-btn-xs", "Reject");
    rejectBtn.type = "button";
    rejectBtn.setAttribute("aria-label", "Reject proposed edit");
    actions.appendChild(acceptBtn);
    actions.appendChild(rejectBtn);
    header.appendChild(actions);
    header.appendChild(titleBlock);
    card.appendChild(header);

    if (!this.anchored) {
      card.appendChild(
        el(
          "p",
          "lemma-cm-diff-note",
          "The text this edit replaces has changed, so it can no longer be placed. Reject it and ask again."
        )
      );
    }

    if (badgeSpecs.length > 0) {
      const badgeRow = el("div", "lemma-cm-diff-badges");
      for (const spec of badgeSpecs) {
        badgeRow.appendChild(el("span", spec.className, spec.text));
      }
      card.appendChild(badgeRow);
    }

    const citeInputs: Array<{ key: string; input: HTMLInputElement }> = [];
    if (citationCheckboxes.length > 0) {
      const citeRow = el("div", "lemma-cm-diff-cites");
      citeRow.appendChild(el("span", "lemma-cm-diff-cites-label", "Keep citations:"));
      for (const c of citationCheckboxes) {
        const label = el("label", "lemma-checkbox-label lemma-cm-diff-cite");
        const input = el("input", "");
        input.type = "checkbox";
        input.checked = c.checked;
        label.appendChild(input);
        label.appendChild(el("code", "", c.citeKey));
        citeRow.appendChild(label);
        citeInputs.push({ key: c.citeKey, input });
      }
      card.appendChild(citeRow);
    }

    let overrideInput: HTMLInputElement | null = null;
    if (hunk.unknown_cite_keys.length > 0) {
      const label = el("label", "lemma-checkbox-label lemma-cm-diff-override");
      overrideInput = el("input", "");
      overrideInput.type = "checkbox";
      overrideInput.checked = this.overrideUnknownCitations;
      label.appendChild(overrideInput);
      label.appendChild(document.createTextNode("Accept despite unknown citation keys"));
      card.appendChild(label);
    }

    const errorLine = el("p", "lemma-cm-diff-error");
    errorLine.setAttribute("role", "alert");
    errorLine.hidden = true;
    card.appendChild(errorLine);

    const syncAcceptState = () => {
      const blocked = !this.anchored || (hunk.unknown_cite_keys.length > 0 && !overrideInput?.checked);
      acceptBtn.disabled = blocked;
      acceptBtn.title = !this.anchored
        ? "The original text was not found"
        : blocked
          ? "Blocked: unknown citation keys"
          : "";
    };
    syncAcceptState();
    overrideInput?.addEventListener("change", syncAcceptState);

    rejectBtn.addEventListener("click", () => {
      if (!view) return;
      const handler = view.state.facet(diffHunkActions).onReject;
      if (handler) handler(view, hunk);
      else rejectProposedHunk(view, hunk.hunk_id);
    });

    acceptBtn.addEventListener("click", async () => {
      const handler = view?.state.facet(diffHunkActions).onAccept;
      if (!view || !handler) return;
      acceptBtn.disabled = true;
      rejectBtn.disabled = true;
      acceptBtn.textContent = "Applying…";
      errorLine.hidden = true;
      let error: string | null;
      try {
        error = await handler(view, hunk, {
          allowUnknownCitations: Boolean(overrideInput?.checked),
          rejectedCiteKeys: citeInputs.filter((c) => !c.input.checked).map((c) => c.key),
        });
      } catch (err: any) {
        error = err?.message || "Could not apply this edit.";
      }
      if (!card.isConnected) return;
      acceptBtn.textContent = "Accept";
      rejectBtn.disabled = false;
      syncAcceptState();
      if (error) {
        errorLine.textContent = error;
        errorLine.hidden = false;
      }
    });

    return card;
  }
}

export class DiffReplacementWidget extends WidgetType {
  hunk: ProposedHunkItem;

  constructor(hunk: ProposedHunkItem) {
    super();
    this.hunk = hunk;
  }

  eq(other: WidgetType): boolean {
    if (!(other instanceof DiffReplacementWidget)) return false;
    return (
      other.hunk.hunk_id === this.hunk.hunk_id &&
      other.hunk.replacement_text === this.hunk.replacement_text
    );
  }

  toDOM(): HTMLElement {
    const block = el("div", "lemma-cm-diff-added");
    const normRepl = normalizeLineEndings(this.hunk.replacement_text);
    if (!normRepl) {
      block.classList.add("is-deletion");
      block.textContent = "The highlighted lines will be deleted.";
      return block;
    }
    for (const line of normRepl.split("\n")) {
      block.appendChild(el("div", "lemma-cm-diff-added-line", line || "\u00a0"));
    }
    return block;
  }
}

const removedLineDecoration = Decoration.line({ class: "lemma-cm-diff-removed-line" });

export function buildDiffDecorations(state: any) {
  const hunks: ProposedHunkItem[] =
    typeof state?.field === "function" ? state.field(diffHunksField, false) ?? [] : [];
  if (hunks.length === 0) return Decoration.none;
  const doc = state.doc;
  const docText: string = doc.toString();
  const ranges: any[] = [];
  const seenRemovedLineFroms = new Set<number>();

  for (const h of hunks) {
    const anchor = resolveHunkAnchor(docText, h);
    if (!anchor.found) {
      ranges.push(
        Decoration.widget({ widget: new InlineDiffHunkWidget(h, false, false), block: true, side: -1 }).range(0)
      );
      continue;
    }
    const safeFrom = Math.max(0, Math.min(doc.length, anchor.from));
    const safeTo = Math.max(safeFrom, Math.min(doc.length, anchor.to));
    const firstLine = doc.lineAt(safeFrom);
    const lastLine =
      safeTo > safeFrom && docText[safeTo - 1] === "\n"
        ? doc.lineAt(safeTo - 1)
        : doc.lineAt(safeTo);
    ranges.push(
      Decoration.widget({ widget: new InlineDiffHunkWidget(h), block: true, side: -1 }).range(firstLine.from)
    );
    if (safeTo > safeFrom) {
      for (let n = firstLine.number; n <= lastLine.number; n++) {
        const lineFrom = doc.line(n).from;
        if (!seenRemovedLineFroms.has(lineFrom)) {
          seenRemovedLineFroms.add(lineFrom);
          ranges.push(removedLineDecoration.range(lineFrom));
        }
      }
    }
    ranges.push(
      Decoration.widget({ widget: new DiffReplacementWidget(h), block: true, side: 1 }).range(lastLine.to)
    );
  }
  return Decoration.set(ranges, true);
}

export interface AcceptHunkOptions {
  view: EditorView;
  currentEtag: string | null;
  hunk: ProposedHunkItem;
  allowUnknownCitations?: boolean;
  rejectedCiteKeys?: string[];
  keyRemapping?: Record<string, string>;
  projectId?: string;
  csrfToken?: string;
  timeoutMs?: number;
  runProgrammaticDispatch?: (apply: () => void) => void;
}

export interface AcceptHunkResult {
  accepted: boolean;
  reanchored: boolean;
  conflict?: boolean;
  blockedReason?: string;
  newEtag?: string | null;
  appliedText?: string;
  conflictCurrentEtag?: string;
  conflictServerContent?: string;
}

export function applyHunkToDocumentText(
  currentDoc: string,
  hunk: ProposedHunkItem
): { ok: true; updatedDoc: string } | { ok: false; reason: string } {
  if (hunk.unknown_cite_keys.length > 0) {
    return {
      ok: false,
      reason: `Blocked due to unknown citation key(s): ${hunk.unknown_cite_keys.join(", ")}`,
    };
  }
  const anchor = resolveHunkAnchor(currentDoc, hunk);
  if (!anchor.found) {
    return {
      ok: false,
      reason: "Original text was modified in the buffer; cannot anchor diff hunk safely.",
    };
  }
  const finalReplacement = normalizeLineEndings(hunk.replacement_text);
  let deleteFrom = anchor.from;
  let deleteTo = anchor.to;
  if (
    finalReplacement === "" &&
    anchor.to > anchor.from &&
    currentDoc[anchor.to - 1] !== "\n" &&
    (anchor.from === 0 || currentDoc[anchor.from - 1] === "\n") &&
    (anchor.to === currentDoc.length || currentDoc[anchor.to] === "\n")
  ) {
    if (anchor.to < currentDoc.length && currentDoc[anchor.to] === "\n") {
      deleteTo += 1;
    } else if (anchor.from > 0 && currentDoc[anchor.from - 1] === "\n") {
      deleteFrom -= 1;
    }
  }
  return {
    ok: true,
    updatedDoc:
      currentDoc.slice(0, deleteFrom) +
      finalReplacement +
      currentDoc.slice(deleteTo),
  };
}

export async function acceptProposedHunk(
  options: AcceptHunkOptions
): Promise<AcceptHunkResult> {
  const {
    view,
    currentEtag,
    hunk,
    allowUnknownCitations = false,
    rejectedCiteKeys = [],
    keyRemapping = {},
    projectId,
    csrfToken,
    timeoutMs = 30000,
    runProgrammaticDispatch,
  } = options;

  if (hunk.unknown_cite_keys.length > 0 && !allowUnknownCitations) {
    return {
      accepted: false,
      reanchored: false,
      blockedReason: `Blocked due to unknown citation key(s): ${hunk.unknown_cite_keys.join(", ")}`,
    };
  }

  const currentDoc = view.state.doc.toString();
  const anchor = resolveHunkAnchor(currentDoc, hunk);
  if (!anchor.found) {
    return {
      accepted: false,
      reanchored: false,
      conflict: true,
      blockedReason:
        "Original text was modified in the buffer; cannot anchor diff hunk safely.",
    };
  }

  const finalReplacement = applyCitationSelectionAndRemapping(
    normalizeLineEndings(hunk.replacement_text),
    rejectedCiteKeys,
    keyRemapping
  );

  let deleteFrom = anchor.from;
  let deleteTo = anchor.to;
  if (
    finalReplacement === "" &&
    anchor.to > anchor.from &&
    currentDoc[anchor.to - 1] !== "\n" &&
    (anchor.from === 0 || currentDoc[anchor.from - 1] === "\n") &&
    (anchor.to === currentDoc.length || currentDoc[anchor.to] === "\n")
  ) {
    if (anchor.to < currentDoc.length && currentDoc[anchor.to] === "\n") {
      deleteTo += 1;
    } else if (anchor.from > 0 && currentDoc[anchor.from - 1] === "\n") {
      deleteFrom -= 1;
    }
  }

  const docBeforePut = currentDoc;
  const updatedDoc =
    currentDoc.slice(0, deleteFrom) +
    finalReplacement +
    currentDoc.slice(deleteTo);

  let newEtag = currentEtag;

  if (projectId && typeof fetch === "function") {
    const activeCsrf = resolveCsrfToken(csrfToken);
    const { signal, cleanup } = createFetchTimeout(timeoutMs);
    try {
      const res = await fetch(encodeProjectFileUrl(projectId, hunk.file_path), {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": activeCsrf,
        },
        body: JSON.stringify({
          content: updatedDoc,
          expected_etag: currentEtag || hunk.base_etag,
        }),
        ...(signal ? { signal } : {}),
      });
      if (res.status === 409) {
        const conflictData = await res.json().catch((err) => {
          console.warn("Failed to parse 409 conflict payload:", err);
          return null;
        });
        const conflictCurrentEtag =
          conflictData && typeof conflictData.current_etag === "string"
            ? conflictData.current_etag
            : undefined;
        const conflictServerContent =
          conflictData && typeof conflictData.server_content === "string"
            ? conflictData.server_content
            : undefined;
        return {
          accepted: false,
          reanchored: anchor.reanchored,
          conflict: true,
          blockedReason: "ETag conflict on disk while saving accepted hunk.",
          ...(conflictCurrentEtag !== undefined ? { conflictCurrentEtag } : {}),
          ...(conflictServerContent !== undefined ? { conflictServerContent } : {}),
        };
      }
      if (!res.ok) {
        const detail = await readHttpErrorDetail(res, "Failed to save file");
        return {
          accepted: false,
          reanchored: anchor.reanchored,
          blockedReason: detail,
        };
      }
      const data = await res.json().catch((err) => {
        console.warn("Failed to parse file save JSON response:", err);
        return null;
      });
      if (data && data.etag) {
        newEtag = data.etag;
      }
    } catch (err) {
      const msg =
        err instanceof Error && err.name === "AbortError"
          ? "Timed out while saving accepted hunk."
          : err instanceof Error
            ? err.message
            : "Network error while saving accepted hunk.";
      console.warn("acceptProposedHunk PUT failed:", err);
      return {
        accepted: false,
        reanchored: anchor.reanchored,
        blockedReason: msg,
      };
    } finally {
      cleanup();
    }
  }

  // Re-check buffer after async PUT so stale offsets never corrupt concurrent edits.
  if (view.state.doc.toString() !== docBeforePut) {
    return {
      accepted: false,
      reanchored: anchor.reanchored,
      conflict: true,
      newEtag,
      blockedReason:
        "Document changed in editor while saving edit; reload or review before re-applying.",
    };
  }

  // Only dispatch buffer mutation and remove hunk after PUT succeeds
  const applyEdit = () => {
    view.dispatch({
      changes: {
        from: deleteFrom,
        to: deleteTo,
        insert: finalReplacement,
      },
      effects: removeDiffHunkEffect.of(hunk.hunk_id),
    });
  };
  if (runProgrammaticDispatch) {
    runProgrammaticDispatch(applyEdit);
  } else {
    applyEdit();
  }

  return {
    accepted: true,
    reanchored: anchor.reanchored,
    newEtag,
    appliedText: finalReplacement,
  };
}

export function rejectProposedHunk(view: EditorView, hunkId: string): void {
  view.dispatch({
    effects: removeDiffHunkEffect.of(hunkId),
  });
}

export function inlineDiffExtension(
  initialHunks: ProposedHunkItem[] = [],
  actions?: DiffHunkActions
) {
  const exts: any[] = [
    typeof (diffHunksField as any).init === "function"
      ? (diffHunksField as any).init(() => initialHunks)
      : diffHunksField,
  ];
  if (actions && typeof (diffHunkActions as any).of === "function") {
    exts.push(diffHunkActions.of(actions));
  }

  if (typeof (EditorView.decorations as any).compute === "function") {
    exts.push(
      (EditorView.decorations as any).compute([diffHunksField, "doc"], buildDiffDecorations)
    );
  }

  return exts;
}
