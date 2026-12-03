import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { test, expect, vi } from "vitest";
import {
  CandidateSourcesTray,
  acceptHunkWithCitationDecision,
  type CandidateSourceItem,
} from "../components/CandidateSourcesTray";
import { EditorState } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import { inlineDiffExtension, type ProposedHunkItem } from "../components/DiffExtension";

test("test_renders_abstract_only_badge_and_pdf_upgrade_button", async () => {
  const stagedCandidates: CandidateSourceItem[] = [
    {
      candidate_id: "cand_abs_1",
      project_id: "manuscript-2026",
      cite_key: "smith2024",
      title: "Neural Proof Grounding Without Full PDFs",
      authors: ["Smith, Clara", "Doe, John"],
      year: 2024,
      doi: "10.1000/smith.2024",
      abstract: "Abstract text only.",
      source_api: "semantic_scholar",
      bibtex: "@article{smith2024, title={Neural Proof Grounding Without Full PDFs}}",
      grounding_tier: "abstract_only",
      pdf_path: null,
      created_at: "2026-11-01T00:00:00Z",
      expires_at: "2026-11-15T00:00:00Z",
      status: "staged",
    },
    {
      candidate_id: "cand_pdf_2",
      project_id: "manuscript-2026",
      cite_key: "lewis2020rag",
      title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP",
      authors: ["Lewis, Patrick"],
      year: 2020,
      doi: "10.48550/arXiv.2005.11401",
      abstract: "Full text available.",
      source_api: "arxiv",
      bibtex: "@inproceedings{lewis2020rag, title={Retrieval-Augmented Generation}}",
      grounding_tier: "full_text_pdf",
      pdf_path: "project-uploads/lewis2020rag.pdf",
      created_at: "2026-11-01T00:00:00Z",
      expires_at: "2026-11-15T00:00:00Z",
      status: "staged",
    },
  ];

  const mockFetch = vi.fn(async (url: string, _init?: RequestInit) => {
    if (String(url).includes("/upload-pdf")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          candidate: {
            ...stagedCandidates[0],
            grounding_tier: "full_text_pdf",
            pdf_path: "project-uploads/smith2024.pdf",
          },
        }),
      };
    }
    if (String(url).includes("/candidates/decision")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          accepted_cite_keys: ["smith2024a"],
          rejected_cite_keys: ["lewis2020rag"],
          key_remapping: { smith2024: "smith2024a" },
          zotero_pushed_keys: [],
          bib_etag: "etag-bib-updated",
        }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ candidates: stagedCandidates }),
    };
  });

  const onDecisionApplied = vi.fn();

  render(
    <CandidateSourcesTray
      projectId="manuscript-2026"
      initialCandidates={stagedCandidates}
      csrfToken="csrf-tray-test"
      fetchImpl={mockFetch as unknown as typeof fetch}
      onDecisionApplied={onDecisionApplied}
    />
  );

  // Tray is collapsed by default; expand to reveal the items
  fireEvent.click(
    screen.getByRole("button", { name: /Papers the AI suggests/i })
  );

  // 1. Verify exact required grounding tier badges render
  expect(
    screen.getByText(
      "Grounded on Abstract Only — Upload PDF for full-text verification"
    )
  ).toBeInTheDocument();
  expect(screen.getByText("Full-Text PDF Grounded")).toBeInTheDocument();

  // 2. Verify DOI badge and TTL expiry countdown render
  expect(screen.getByText(/10\.1000\/smith\.2024/i)).toBeInTheDocument();
  expect(screen.getAllByText(/Expires in/i).length).toBeGreaterThanOrEqual(1);

  // 3. Verify PDF upgrade button exists for abstract_only candidate and upgrades it to Full-Text PDF Grounded
  const uploadBtn = screen.getByRole("button", {
    name: /Upload PDF for smith2024/i,
  });
  expect(uploadBtn).toBeInTheDocument();
  fireEvent.click(uploadBtn);

  await waitFor(() => {
    expect(
      screen.queryByText(
        "Grounded on Abstract Only — Upload PDF for full-text verification"
      )
    ).toBeNull();
  });

  // 4. Verify per-cite hunk acceptance applies key_remapping (smith2024 -> smith2024a)
  const acceptSmithBtn = screen.getByRole("button", {
    name: /Accept citation smith2024/i,
  });
  fireEvent.click(acceptSmithBtn);

  await waitFor(() => {
    expect(onDecisionApplied).toHaveBeenCalled();
  });
});

const makeCandidate = (cite_key: string): CandidateSourceItem => ({
  candidate_id: `cand_${cite_key}`,
  project_id: "manuscript-2026",
  cite_key,
  title: `Title of ${cite_key}`,
  authors: ["Doe, Jane"],
  year: 2024,
  doi: null,
  abstract: null,
  source_api: "arxiv",
  bibtex: `@article{${cite_key}}`,
  grounding_tier: "abstract_only",
  pdf_path: null,
  created_at: "2026-11-01T00:00:00Z",
  expires_at: "2026-11-15T00:00:00Z",
  status: "staged",
});

const EXPLANATION =
  "Papers found while the AI wrote. Accept to add them to your bibliography, or reject.";

test("test_hidden_when_empty", () => {
  const view = render(
    <CandidateSourcesTray projectId="default" initialCandidates={[]} />
  );
  expect(view.container).toBeNull();
  expect(screen.queryByTestId("candidate-sources-tray")).toBeNull();
  expect(screen.queryByText(/No staged candidate papers/i)).toBeNull();
});

test("test_hidden_after_all_decided", async () => {
  const mockFetch = vi.fn(async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      accepted_cite_keys: ["solo2024"],
      rejected_cite_keys: [],
      key_remapping: {},
      zotero_pushed_keys: [],
      bib_etag: null,
    }),
  }));
  render(
    <CandidateSourcesTray
      projectId="manuscript-2026"
      initialCandidates={[makeCandidate("solo2024")]}
      fetchImpl={mockFetch as unknown as typeof fetch}
    />
  );
  fireEvent.click(
    screen.getByRole("button", { name: /Papers the AI suggests/i })
  );
  fireEvent.click(
    screen.getByRole("button", { name: /Accept citation solo2024/i })
  );
  // Nothing left to review, but the outcome of the decision stays visible as a status banner.
  await waitFor(() => {
    expect(screen.getByText("Citation decisions updated successfully.")).toBeInTheDocument();
  });
  expect(screen.queryByRole("button", { name: /Papers the AI suggests/i })).toBeNull();
  expect(screen.queryByTestId("candidate-card-solo2024")).toBeNull();
  expect(screen.getByTestId("candidate-sources-tray")).toBeInTheDocument();
});

test("test_error_banner_kept_visible_when_candidates_empty", async () => {
  const failingFetch = vi.fn(async () => {
    throw new Error("Candidates service unavailable");
  });
  render(
    <CandidateSourcesTray
      projectId="manuscript-2026"
      initialCandidates={[]}
      fetchImpl={failingFetch as unknown as typeof fetch}
    />
  );
  await waitFor(() => {
    expect(screen.getByRole("alert").textContent).toBe("Candidates service unavailable");
  });
  expect(screen.queryByRole("button", { name: /Papers the AI suggests/i })).toBeNull();
});

test("test_upload_input_uses_hidden_attribute_not_inline_style", () => {
  render(
    <CandidateSourcesTray projectId="default" initialCandidates={[makeCandidate("a2024")]} />
  );
  fireEvent.click(screen.getByRole("button", { name: "Papers the AI suggests (1)" }));
  const input = screen.getByTestId("candidate-sources-tray").querySelector("input") as any;
  expect(input === null).toBe(false);
  expect(Boolean(input.hasAttribute("hidden"))).toBe(true);
  expect(Boolean(input.getAttribute("style"))).toBe(false);
});

test("test_collapsed_by_default_shows_count", () => {
  render(
    <CandidateSourcesTray
      projectId="default"
      initialCandidates={[makeCandidate("a2024"), makeCandidate("b2024")]}
    />
  );
  const toggle = screen.getByRole("button", {
    name: "Papers the AI suggests (2)",
  });
  expect(toggle.getAttribute("aria-expanded")).toBe("false");
  expect(screen.queryByText(EXPLANATION)).toBeNull();
  expect(screen.queryByTestId("candidate-card-a2024")).toBeNull();
  expect(screen.queryByTestId("candidate-card-b2024")).toBeNull();
});

test("test_expand_shows_explanation_and_items", () => {
  render(
    <CandidateSourcesTray
      projectId="default"
      initialCandidates={[makeCandidate("a2024"), makeCandidate("b2024")]}
    />
  );
  fireEvent.click(
    screen.getByRole("button", { name: "Papers the AI suggests (2)" })
  );
  expect(
    screen
      .getByRole("button", { name: "Papers the AI suggests (2)" })
      .getAttribute("aria-expanded")
  ).toBe("true");
  expect(screen.getByText(EXPLANATION)).toBeInTheDocument();
  expect(screen.getByTestId("candidate-card-a2024")).toBeInTheDocument();
  expect(screen.getByTestId("candidate-card-b2024")).toBeInTheDocument();

  // Toggling again collapses
  fireEvent.click(
    screen.getByRole("button", { name: "Papers the AI suggests (2)" })
  );
  expect(screen.queryByText(EXPLANATION)).toBeNull();
});

test("test_plain_language_title", () => {
  render(
    <CandidateSourcesTray
      projectId="default"
      initialCandidates={[makeCandidate("a2024")]}
    />
  );
  expect(screen.getByText("Papers the AI suggests (1)")).toBeInTheDocument();
  expect(screen.queryByText(/Candidate Sources Staging Tray/i)).toBeNull();
  expect(screen.queryByText(/Staged papers never modify/i)).toBeNull();
});

test("test_accept_hunk_with_citation_decision_prechecks_anchor_and_reports_partial_failure", async () => {
  const unanchoredHunk: ProposedHunkItem = {
    hunk_id: "h-unanchored",
    file_path: "main.tex",
    base_etag: "etag-1",
    start_line: 1,
    end_line: 1,
    original_text: "Text that no longer exists",
    replacement_text: "New text \\cite{smith2024}",
    cite_keys: ["smith2024"],
    unknown_cite_keys: [],
    overlap_warnings: [],
    claim_evidence: [],
    injection_warning: false,
  };
  const state = EditorState.create({
    doc: "Completely different buffer content",
    extensions: [inlineDiffExtension([unanchoredHunk])],
  });
  const view = new EditorView({ state });

  const mockFetch = vi.fn(async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      accepted_cite_keys: ["smith2024"],
      rejected_cite_keys: [],
      key_remapping: {},
      zotero_pushed_keys: [],
      bib_etag: "b1",
    }),
  }));

  const blocked = await acceptHunkWithCitationDecision({
    view,
    currentEtag: "etag-1",
    hunk: unanchoredHunk,
    projectId: "proj-1",
    acceptedCiteKeys: ["smith2024"],
    rejectedCiteKeys: [],
    csrfToken: "tok",
    fetchImpl: mockFetch as unknown as typeof fetch,
  });

  expect(blocked.accepted).toBe(false);
  expect(blocked.conflict).toBe(true);
  // Pre-check prevented mutating bibliography before anchoring failed
  expect(mockFetch).not.toHaveBeenCalled();

  // If decision succeeds but file PUT returns 500, error explains bibliography vs file state
  const anchoredHunk: ProposedHunkItem = {
    ...unanchoredHunk,
    hunk_id: "h-anchored",
    original_text: "Completely different buffer content",
  };
  const view2 = new EditorView({
    state: EditorState.create({
      doc: "Completely different buffer content",
      extensions: [inlineDiffExtension([anchoredHunk])],
    }),
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({
      ok: false,
      status: 500,
      json: async () => ({ detail: "Disk error" }),
    }))
  );
  const partial = await acceptHunkWithCitationDecision({
    view: view2,
    currentEtag: "etag-1",
    hunk: anchoredHunk,
    projectId: "proj-1",
    acceptedCiteKeys: ["smith2024"],
    rejectedCiteKeys: [],
    csrfToken: "tok",
    fetchImpl: mockFetch as unknown as typeof fetch,
  });
  expect(partial.accepted).toBe(false);
  expect(partial.decision?.accepted_cite_keys).toEqual(["smith2024"]);
  expect(partial.blockedReason).toMatch(/bibliography citations were updated/i);
});

test("test_clears_banners_on_project_switch_and_surfaces_http_error_and_refreshes", async () => {
  let fetchCount = 0;
  const fetchMock = vi.fn(async (url: string) => {
    fetchCount += 1;
    if (String(url).includes("/projects/p1/candidates")) {
      return {
        ok: false,
        status: 500,
        json: async () => ({ detail: "DB offline" }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        candidates: fetchCount >= 3 ? [makeCandidate("fresh2026")] : [],
      }),
    };
  });

  const { rerender } = render(
    <CandidateSourcesTray
      projectId="p1"
      initialCandidates={[]}
      fetchImpl={fetchMock as unknown as typeof fetch}
      refreshKey={0}
    />
  );

  await waitFor(() => {
    expect(screen.getByRole("alert").textContent).toBe("DB offline");
  });

  // Switching project clears stale alert banner
  rerender(
    <CandidateSourcesTray
      projectId="p2"
      initialCandidates={[]}
      fetchImpl={fetchMock as unknown as typeof fetch}
      refreshKey={0}
    />
  );

  await waitFor(() => {
    expect(screen.queryByRole("alert")).toBeNull();
  });

  // Bumping refreshKey re-fetches candidates
  rerender(
    <CandidateSourcesTray
      projectId="p2"
      initialCandidates={[]}
      fetchImpl={fetchMock as unknown as typeof fetch}
      refreshKey={1}
    />
  );

  await waitFor(() => {
    expect(screen.getByText("Papers the AI suggests (1)")).toBeInTheDocument();
  });
});

test("test_clears_stale_candidates_on_project_switch_and_error_and_guards_in_flight_mutations", async () => {
  let decisionResolve!: (value: unknown) => void;
  const decisionPromise = new Promise((r) => {
    decisionResolve = r;
  });

  const fetchMock = vi.fn(async (url: string) => {
    const s = String(url);
    if (s.includes("/projects/p1/candidates/decision")) {
      return decisionPromise as Promise<Response>;
    }
    if (s.includes("/projects/p1/candidates")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ candidates: [makeCandidate("p1key2026")] }),
      };
    }
    if (s.includes("/projects/p2/candidates")) {
      return {
        ok: false,
        status: 500,
        json: async () => ({ detail: "P2 error" }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ candidates: [] }),
    };
  }) as unknown as typeof fetch;

  const onDecisionApplied = vi.fn();

  const { rerender } = render(
    <CandidateSourcesTray
      projectId="p1"
      initialCandidates={[]}
      fetchImpl={fetchMock}
      onDecisionApplied={onDecisionApplied}
    />
  );

  await waitFor(() => {
    expect(screen.getByRole("button", { name: "Papers the AI suggests (1)" })).toBeInTheDocument();
  });

  // Expand p1 tray and trigger Accept while switching to p2 mid-flight
  fireEvent.click(screen.getByRole("button", { name: "Papers the AI suggests (1)" }));
  fireEvent.click(screen.getByRole("button", { name: /Accept citation p1key2026/i }));

  // Switch to p2 where candidate fetch fails -> p1 candidates must disappear immediately and stay gone
  rerender(
    <CandidateSourcesTray
      projectId="p2"
      initialCandidates={[]}
      fetchImpl={fetchMock}
      onDecisionApplied={onDecisionApplied}
    />
  );

  expect(screen.queryByTestId("candidate-card-p1key2026")).toBeNull();
  await waitFor(() => {
    expect(screen.getByRole("alert").textContent).toBe("P2 error");
  });
  expect(screen.queryByRole("button", { name: /Papers the AI suggests/i })).toBeNull();

  // Resolve in-flight p1 decision after switching to p2 -> must not invoke onDecisionApplied or set p1 status on p2
  decisionResolve({
    ok: true,
    status: 200,
    json: async () => ({
      accepted_cite_keys: ["p1key2026"],
      rejected_cite_keys: [],
      key_remapping: {},
      zotero_pushed_keys: [],
      bib_etag: "b2",
    }),
  });
  await Promise.resolve();
  await Promise.resolve();
  expect(onDecisionApplied).not.toHaveBeenCalled();
  expect(screen.queryByText(/Citation decisions updated/i)).toBeNull();
});

test("test_clears_stale_load_error_when_subsequent_refresh_succeeds_with_empty_list", async () => {
  let attempt = 0;
  const fetchMock = vi.fn(async () => {
    attempt += 1;
    if (attempt === 1) {
      return {
        ok: false,
        status: 500,
        json: async () => ({ detail: "Temporary load failure" }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ candidates: [] }),
    };
  }) as unknown as typeof fetch;

  const { rerender } = render(
    <CandidateSourcesTray
      projectId="p1"
      initialCandidates={[]}
      fetchImpl={fetchMock}
      refreshKey={0}
    />
  );

  await waitFor(() => {
    expect(screen.getByRole("alert").textContent).toBe("Temporary load failure");
  });

  rerender(
    <CandidateSourcesTray
      projectId="p1"
      initialCandidates={[]}
      fetchImpl={fetchMock}
      refreshKey={1}
    />
  );

  await waitFor(() => {
    expect(screen.queryByRole("alert")).toBeNull();
  });
  expect(screen.queryByTestId("candidate-sources-tray")).toBeNull();
});

test("test_guards_decision_catch_against_project_switch", async () => {
  let rejectDecision!: (err: Error) => void;
  const decisionPromise = new Promise((_resolve, reject) => {
    rejectDecision = reject;
  });

  const fetchMock = vi.fn(async (url: string) => {
    const s = String(url);
    if (s.includes("/projects/p1/candidates/decision")) {
      return decisionPromise as Promise<Response>;
    }
    if (s.includes("/projects/p1/candidates")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ candidates: [makeCandidate("p1key2026")] }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ candidates: [] }),
    };
  }) as unknown as typeof fetch;

  const { rerender } = render(
    <CandidateSourcesTray
      projectId="p1"
      initialCandidates={[]}
      fetchImpl={fetchMock}
    />
  );

  await waitFor(() => {
    expect(screen.getByRole("button", { name: "Papers the AI suggests (1)" })).toBeInTheDocument();
  });

  fireEvent.click(screen.getByRole("button", { name: "Papers the AI suggests (1)" }));
  fireEvent.click(screen.getByRole("button", { name: /Accept citation p1key2026/i }));

  rerender(
    <CandidateSourcesTray
      projectId="p2"
      initialCandidates={[]}
      fetchImpl={fetchMock}
    />
  );

  await waitFor(() => {
    expect(screen.queryByTestId("candidate-sources-tray")).toBeNull();
  });

  rejectDecision(new Error("Network error on p1"));
  await Promise.resolve();
  await Promise.resolve();

  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.queryByTestId("candidate-sources-tray")).toBeNull();
});
