import { test, expect, vi } from "vitest";
import { EditorState } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import {
  type ProposedHunkItem,
  InlineDiffHunkWidget,
  DiffReplacementWidget,
  inlineDiffExtension,
  diffHunksField,
  acceptProposedHunk,
  rejectProposedHunk,
  resolveHunkAnchor,
  buildDiffDecorations,
  normalizeFilePath,
  encodeProjectFileUrl,
} from "../components/DiffExtension";

test("test_accept_hunk_verifies_base_etag_reanchors_shifted_lines_and_reject_discards", async () => {
  const initialDoc = [
    "\\documentclass{article}",
    "\\begin{document}",
    "\\section{Introduction}",
    "Original claim before editing.",
    "\\end{document}",
  ].join("\n");

  const hunk1: ProposedHunkItem = {
    hunk_id: "hunk-1",
    file_path: "main.tex",
    base_etag: "etag-v1",
    start_line: 4,
    end_line: 4,
    original_text: "Original claim before editing.",
    replacement_text: "Revised claim with verified citations \\cite{vaswani2017attention, smith2024}.",
    cite_keys: ["vaswani2017attention", "smith2024"],
    unknown_cite_keys: [],
    overlap_warnings: [],
    claim_evidence: [],
    injection_warning: false,
  };

  const hunk2: ProposedHunkItem = {
    hunk_id: "hunk-2",
    file_path: "main.tex",
    base_etag: "etag-v1",
    start_line: 3,
    end_line: 3,
    original_text: "\\section{Introduction}",
    replacement_text: "\\section{Background and Introduction}",
    cite_keys: [],
    unknown_cite_keys: [],
    overlap_warnings: [],
    claim_evidence: [],
    injection_warning: false,
  };

  const state = EditorState.create({
    doc: initialDoc,
    extensions: [inlineDiffExtension([hunk1, hunk2])],
  });
  const view = new EditorView({ state });

  // Reject hunk2 first -> document text unchanged, hunk2 removed from state field
  rejectProposedHunk(view, "hunk-2");
  expect(view.state.doc.toString()).toBe(initialDoc);
  const remainingAfterReject = view.state.field(diffHunksField);
  expect(remainingAfterReject.map((h: ProposedHunkItem) => h.hunk_id)).toEqual(["hunk-1"]);

  // Simulate user inserting 2 comment lines at top of buffer before accepting hunk1 (lines shift down by 2)
  const shiftedDoc = "% Added comment line 1\n% Added comment line 2\n" + initialDoc;
  view.dispatch({
    changes: { from: 0, to: view.state.doc.length, insert: shiftedDoc },
  });

  const putCalls: Array<{ url: string; body: any }> = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      putCalls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : null });
      return {
        ok: true,
        status: 200,
        json: async () => ({ etag: "etag-v2", path: "main.tex", size_bytes: 120 }),
      };
    })
  );

  // Accept hunk1 with re-anchoring and key collision remapping (smith2024 -> smith2024a)
  const result = await acceptProposedHunk({
    view,
    currentEtag: "etag-v1",
    hunk: hunk1,
    projectId: "manuscript-proj",
    keyRemapping: { smith2024: "smith2024a" },
  });

  expect(result.accepted).toBe(true);
  expect(result.reanchored).toBe(true);
  const updatedDoc = view.state.doc.toString();
  expect(updatedDoc).toContain("% Added comment line 1");
  expect(updatedDoc).toContain(
    "Revised claim with verified citations \\cite{vaswani2017attention, smith2024a}."
  );
  expect(updatedDoc).not.toContain("Original claim before editing.");
  expect(putCalls.length).toBe(1);
  expect(putCalls[0].body.expected_etag).toBe("etag-v1");
});

test("test_hunk_with_unknown_cite_key_or_injection_warning_renders_badges", async () => {
  const doc = "\\section{Methods}\nBaseline description.\n";
  const riskyHunk: ProposedHunkItem = {
    hunk_id: "hunk-risky",
    file_path: "main.tex",
    base_etag: "etag-v1",
    start_line: 2,
    end_line: 2,
    original_text: "Baseline description.",
    replacement_text: "Manipulated text citing \\cite{hallucinated2099, valid2024}.",
    cite_keys: ["hallucinated2099", "valid2024"],
    unknown_cite_keys: ["hallucinated2099"],
    overlap_warnings: [{ matched_text: "eight consecutive words copied verbatim from source", word_count: 8 }],
    claim_evidence: [],
    injection_warning: true,
  };

  const widget = new InlineDiffHunkWidget(riskyHunk);
  const rendered = widget.toDOM();

  expect(rendered.textContent).toContain("hallucinated2099");
  expect(rendered.textContent).toMatch(/Unknown Citation/i);
  expect(rendered.textContent).toMatch(/Prompt-Injection Warning/i);
  expect(rendered.textContent).toMatch(/Copy-overlap check/i);
  expect(rendered.acceptBlocked).toBe(true);

  // Silent acceptance without override must be blocked when unknown_cite_keys is non-empty
  const state = EditorState.create({
    doc,
    extensions: [inlineDiffExtension([riskyHunk])],
  });
  const view = new EditorView({ state });

  const blockedAttempt = await acceptProposedHunk({
    view,
    currentEtag: "etag-v1",
    hunk: riskyHunk,
    allowUnknownCitations: false,
  });
  expect(blockedAttempt.accepted).toBe(false);
  expect(blockedAttempt.blockedReason).toMatch(/unknown citation/i);
  expect(view.state.doc.toString()).toBe(doc);
});

test("test_inline_diff_extension_initializes_with_factory_function_without_type_error", () => {
  // CodeMirror 6 StateField.init expects a factory function (state: EditorState) => Value.
  // Passing raw array causes TypeError: ((intermediate value) || this.createF) is not a function
  // when EditorState is created (e.g. when opening or creating a project).
  const state = EditorState.create({
    doc: "\\begin{document}\nHello World\n\\end{document}",
    extensions: [inlineDiffExtension()],
  });
  expect(state.field(diffHunksField)).toEqual([]);
});

function makeBaseHunk(overrides: Partial<ProposedHunkItem> = {}): ProposedHunkItem {
  return {
    hunk_id: "h-test",
    file_path: "main.tex",
    base_etag: "etag-1",
    start_line: 1,
    end_line: 1,
    original_text: "",
    replacement_text: "",
    cite_keys: [],
    unknown_cite_keys: [],
    overlap_warnings: [],
    claim_evidence: [],
    injection_warning: false,
    ...overrides,
  };
}

test("test_normalize_file_path_and_encode_project_file_url", () => {
  expect(normalizeFilePath("")).toBe("");
  expect(normalizeFilePath(".")).toBe("");
  expect(normalizeFilePath("/")).toBe("");
  expect(normalizeFilePath("./sections//intro.tex")).toBe("sections/intro.tex");
  expect(normalizeFilePath("/sections\\nested\\a.tex")).toBe("sections/nested/a.tex");
  expect(encodeProjectFileUrl("proj#1", "")).toBe("/api/projects/proj%231/files/");
  expect(encodeProjectFileUrl("proj#1", "./dir/a#b?c%d.tex")).toBe(
    "/api/projects/proj%231/files/dir/a%23b%3Fc%25d.tex"
  );
});

test("test_resolve_hunk_anchor_handles_crlf_empty_insert_boundaries_and_ties", () => {
  // 1. CRLF normalization on docText and original_text
  const crlfAnchor = resolveHunkAnchor(
    "line1\r\nline2\r\n",
    makeBaseHunk({ start_line: 2, end_line: 2, original_text: "line2" })
  );
  expect(crlfAnchor.found).toBe(true);
  expect("line1\r\nline2\r\n".slice(crlfAnchor.from, crlfAnchor.to)).toBe("line2");

  // 2. Empty original_text on empty and non-empty docs with OOB start_line
  const emptyDocAnchor = resolveHunkAnchor("", makeBaseHunk({ start_line: 1, end_line: 1, original_text: "" }));
  expect(emptyDocAnchor).toEqual({
    found: true,
    from: 0,
    to: 0,
    startLine: 1,
    endLine: 1,
    reanchored: false,
  });

  const clampedInsert = resolveHunkAnchor(
    "alpha\nbeta",
    makeBaseHunk({ start_line: 99, end_line: 99, original_text: "" })
  );
  expect(clampedInsert.found).toBe(true);
  expect(clampedInsert.from).toBe("alpha\nbeta".length);
  expect(clampedInsert.reanchored).toBe(true);

  const lineBoundaryInsert = resolveHunkAnchor(
    "alpha\nbeta",
    makeBaseHunk({ start_line: 2, end_line: 2, original_text: "" })
  );
  expect(lineBoundaryInsert).toEqual({
    found: true,
    from: 6,
    to: 6,
    startLine: 2,
    endLine: 2,
    reanchored: false,
  });

  // 3. Partial-line selection match when unique vs ambiguous on span
  const partialUnique = resolveHunkAnchor(
    "Here is a wordy phrase in prose.",
    makeBaseHunk({
      start_line: 1,
      end_line: 1,
      original_text: "wordy phrase",
      source_surface: "quick_action",
    })
  );
  expect(partialUnique.found).toBe(true);
  expect("Here is a wordy phrase in prose.".slice(partialUnique.from, partialUnique.to)).toBe("wordy phrase");

  const partialDup = resolveHunkAnchor(
    "foo and foo",
    makeBaseHunk({ start_line: 1, end_line: 1, original_text: "foo", source_surface: "quick_action" })
  );
  expect(partialDup.found).toBe(false);

  // 4. Whole-doc re-anchoring enforces line boundaries ("foo" must never match "foobar")
  const midLineBlocked = resolveHunkAnchor(
    "foobar\nbaz",
    makeBaseHunk({ start_line: 2, end_line: 2, original_text: "foo" })
  );
  expect(midLineBlocked.found).toBe(false);

  const lineBoundaryMatched = resolveHunkAnchor(
    "foobar\nfoo",
    makeBaseHunk({ start_line: 1, end_line: 1, original_text: "foo" })
  );
  expect(lineBoundaryMatched.found).toBe(true);
  expect(lineBoundaryMatched.startLine).toBe(2);
  expect(lineBoundaryMatched.reanchored).toBe(true);

  // 5. Equidistant duplicate ties return found: false
  const tieAmbiguous = resolveHunkAnchor(
    "\\item One\n\\item Two\n\\item One",
    makeBaseHunk({ start_line: 2, end_line: 2, original_text: "\\item One" })
  );
  expect(tieAmbiguous.found).toBe(false);
});

test("test_full_line_deletion_strips_newline_and_accept_protects_concurrent_edit", async () => {
  const initialDoc = "line1\nline2\nline3";
  const delHunk = makeBaseHunk({
    hunk_id: "del-1",
    file_path: "sub/a#b?.tex",
    start_line: 2,
    end_line: 2,
    original_text: "line2",
    replacement_text: "",
  });

  const state = EditorState.create({
    doc: initialDoc,
    extensions: [inlineDiffExtension([delHunk])],
  });
  const view = new EditorView({ state });

  const calls: Array<{ url: string; csrf: string | null }> = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({
        url,
        csrf: (init?.headers as Record<string, string>)?.["X-CSRF-Token"] ?? null,
      });
      return {
        ok: true,
        status: 200,
        json: async () => ({ etag: "etag-v2" }),
      };
    })
  );

  const res = await acceptProposedHunk({
    view,
    currentEtag: "etag-1",
    hunk: delHunk,
    projectId: "proj 1",
    csrfToken: "explicit-csrf",
  });

  expect(res.accepted).toBe(true);
  expect(view.state.doc.toString()).toBe("line1\nline3");
  expect(calls[0].url).toBe("/api/projects/proj%201/files/sub/a%23b%3F.tex");
  expect(calls[0].csrf).toBe("explicit-csrf");

  // Concurrent edit during PUT aborts dispatch instead of corrupting buffer with stale offsets
  const concurrentHunk = makeBaseHunk({
    hunk_id: "conc-1",
    start_line: 1,
    end_line: 1,
    original_text: "line1",
    replacement_text: "LINE ONE",
  });
  const concView = new EditorView({
    state: EditorState.create({
      doc: "line1\nline3",
      extensions: [inlineDiffExtension([concurrentHunk])],
    }),
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      concView.dispatch({ changes: { from: 0, to: 5, insert: "USER EDITED" } });
      return { ok: true, status: 200, json: async () => ({ etag: "etag-v3" }) };
    })
  );

  const concRes = await acceptProposedHunk({
    view: concView,
    currentEtag: "etag-v2",
    hunk: concurrentHunk,
    projectId: "proj 1",
  });
  expect(concRes.accepted).toBe(false);
  expect(concRes.conflict).toBe(true);
  expect(concView.state.doc.toString()).toBe("USER EDITED\nline3");
});

test("test_widget_eq_uses_instanceof_and_decorations_handle_trailing_newline", () => {
  const hunk = makeBaseHunk({
    hunk_id: "w-1",
    start_line: 1,
    end_line: 1,
    original_text: "line1\n",
    replacement_text: "new1\n",
    integrity: {
      tier: 3,
      category: "citation",
      reasons: ["Includes citation"],
      flags: { has_citations: true, substantive_prose: true },
      suggested_purpose: "Draft",
    },
  });
  const w1 = new InlineDiffHunkWidget(hunk);
  const w2 = new DiffReplacementWidget(hunk);
  expect(w1.eq(w2)).toBe(false);
  expect(w2.eq(w1)).toBe(false);

  const card = w1.toDOM();
  expect(card.textContent).toContain("Compliance Check (Tier 3)");
  expect(card.textContent).toContain("Disclosure Notice (Tier 2)");

  // Trailing newline in original_text must not mark line 2 as removed
  const state = EditorState.create({
    doc: "line1\nline2\n",
    extensions: [inlineDiffExtension([hunk])],
  });
  const decos = buildDiffDecorations(state);
  const removedLines: number[] = [];
  const iter = decos.iter();
  while (iter.value) {
    if (iter.value?.spec?.class === "lemma-cm-diff-removed-line") {
      removedLines.push(state.doc.lineAt(iter.from).number);
    }
    iter.next();
  }
  expect(removedLines).toEqual([1]);
});

test("test_resolve_hunk_anchor_boundary_scan_and_multiline_quick_action", () => {
  // Mid-word "foobar" must not make "foo" look ambiguous in span [1..1]
  const fooBeforeFoobar = resolveHunkAnchor(
    "foo foobar",
    makeBaseHunk({ start_line: 1, end_line: 1, original_text: "foo" })
  );
  expect(fooBeforeFoobar.found).toBe(true);
  expect(fooBeforeFoobar.from).toBe(0);
  expect(fooBeforeFoobar.to).toBe(3);

  const foobarBeforeFoo = resolveHunkAnchor(
    "foobar foo",
    makeBaseHunk({ start_line: 1, end_line: 1, original_text: "foo" })
  );
  expect(foobarBeforeFoo.found).toBe(true);
  expect(foobarBeforeFoo.from).toBe(7);
  expect(foobarBeforeFoo.to).toBe(10);

  // Multi-line partial quick_action inside [start_line .. end_line]
  const multiDoc = "Start wordy\nsentence end.";
  const multiInSpan = resolveHunkAnchor(
    multiDoc,
    makeBaseHunk({
      start_line: 1,
      end_line: 2,
      original_text: "wordy\nsentence",
      source_surface: "quick_action",
    })
  );
  expect(multiInSpan.found).toBe(true);
  expect(multiDoc.slice(multiInSpan.from, multiInSpan.to)).toBe("wordy\nsentence");

  // Shifted multi-line partial quick_action re-anchors across whole doc
  const shiftedMultiDoc = "% comment 1\n% comment 2\nStart wordy\nsentence end.";
  const multiShifted = resolveHunkAnchor(
    shiftedMultiDoc,
    makeBaseHunk({
      start_line: 1,
      end_line: 2,
      original_text: "wordy\nsentence",
      source_surface: "quick_action",
    })
  );
  expect(multiShifted.found).toBe(true);
  expect(multiShifted.reanchored).toBe(true);
  expect(multiShifted.startLine).toBe(3);
  expect(shiftedMultiDoc.slice(multiShifted.from, multiShifted.to)).toBe("wordy\nsentence");
});

test("test_accept_proposed_hunk_surfaces_409_conflict_etag_and_server_content", async () => {
  const hunk = makeBaseHunk({
    hunk_id: "h-409",
    start_line: 1,
    end_line: 1,
    original_text: "old",
    replacement_text: "new",
  });
  const view = new EditorView({
    state: EditorState.create({ doc: "old", extensions: [inlineDiffExtension([hunk])] }),
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({
      ok: false,
      status: 409,
      json: async () => ({
        detail: "ETag conflict",
        current_etag: "etag-disk-2",
        server_content: "disk content",
      }),
    }))
  );
  const res = await acceptProposedHunk({
    view,
    currentEtag: "etag-1",
    hunk,
    projectId: "proj-1",
  });
  expect(res.accepted).toBe(false);
  expect(res.conflict).toBe(true);
  expect(res.conflictCurrentEtag).toBe("etag-disk-2");
  expect(res.conflictServerContent).toBe("disk content");
});


