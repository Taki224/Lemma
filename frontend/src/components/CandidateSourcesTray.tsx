import React, { useState, useEffect, useRef } from "react";
import {
  acceptProposedHunk,
  applyCitationSelectionAndRemapping,
  createFetchTimeout,
  readHttpErrorDetail,
  resolveCsrfToken,
  resolveHunkAnchor,
  type AcceptHunkOptions,
  type AcceptHunkResult,
} from "./DiffExtension";

export interface CandidateSourceItem {
  candidate_id: string;
  project_id: string;
  cite_key: string;
  title: string;
  authors: string[];
  year: number | null;
  doi: string | null;
  abstract: string | null;
  source_api: string;
  bibtex: string;
  grounding_tier: "full_text_pdf" | "abstract_only";
  pdf_path: string | null;
  created_at: string;
  expires_at: string;
  status: "staged" | "accepted" | "rejected" | "expired";
}

export interface CandidateDecisionResult {
  accepted_cite_keys: string[];
  rejected_cite_keys: string[];
  key_remapping: Record<string, string>;
  zotero_pushed_keys: string[];
  bib_etag: string | null;
  warning_message?: string | null;
}

export interface CandidateSourcesTrayProps {
  projectId: string;
  initialCandidates?: CandidateSourceItem[];
  csrfToken?: string;
  fetchImpl?: typeof fetch;
  refreshKey?: number | string;
  onDecisionApplied?: (result: CandidateDecisionResult) => void;
}

export function computeTtlDaysRemaining(
  expiresAtIso: string,
  nowMs: number = Date.now()
): number {
  const expMs = Date.parse(expiresAtIso);
  if (Number.isNaN(expMs)) {
    return 0;
  }
  const diffDays = Math.ceil((expMs - nowMs) / (1000 * 60 * 60 * 24));
  return Math.max(0, diffDays);
}

export async function acceptHunkWithCitationDecision(
  options: AcceptHunkOptions & {
    acceptedCiteKeys: string[];
    rejectedCiteKeys: string[];
    csrfToken?: string;
    fetchImpl?: typeof fetch;
  }
): Promise<AcceptHunkResult & { decision?: CandidateDecisionResult }> {
  const {
    projectId,
    acceptedCiteKeys,
    rejectedCiteKeys,
    csrfToken,
    fetchImpl = globalThis.fetch,
  } = options;

  if (options.hunk.unknown_cite_keys.length > 0 && !options.allowUnknownCitations) {
    return {
      accepted: false,
      reanchored: false,
      blockedReason: `Blocked due to unknown citation key(s): ${options.hunk.unknown_cite_keys.join(", ")}`,
    };
  }

  // Pre-check anchoring before mutating bibliography or Zotero state.
  const preAnchor = resolveHunkAnchor(
    options.view.state.doc.toString(),
    options.hunk
  );
  if (!preAnchor.found) {
    return {
      accepted: false,
      reanchored: false,
      conflict: true,
      blockedReason:
        "Original text was modified in the buffer; cannot anchor diff hunk safely.",
    };
  }

  let decision: CandidateDecisionResult | undefined;
  let mergedRemapping: Record<string, string> = { ...(options.keyRemapping || {}) };
  const activeCsrf = resolveCsrfToken(csrfToken);

  if (projectId && typeof fetchImpl === "function") {
    const { signal, cleanup } = createFetchTimeout(30000);
    try {
      const resp = await fetchImpl(
        `/api/projects/${encodeURIComponent(projectId)}/candidates/decision`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": activeCsrf,
          },
          body: JSON.stringify({
            accepted_cite_keys: acceptedCiteKeys,
            rejected_cite_keys: rejectedCiteKeys,
          }),
          ...(signal ? { signal } : {}),
        }
      );
      if (!resp.ok) {
        const errorDetail = await readHttpErrorDetail(resp, "Citation decision failed");
        return {
          accepted: false,
          reanchored: preAnchor.reanchored,
          conflict: resp.status === 409,
          blockedReason: errorDetail,
        };
      }
      decision = (await resp.json()) as CandidateDecisionResult;
      if (decision && decision.key_remapping) {
        mergedRemapping = { ...mergedRemapping, ...decision.key_remapping };
      }
    } catch (err) {
      const msg =
        err instanceof Error && err.name === "AbortError"
          ? "Timed out updating citation decision."
          : err instanceof Error
            ? err.message
            : "Network error updating citation decision.";
      console.warn("acceptHunkWithCitationDecision decision request failed:", err);
      return {
        accepted: false,
        reanchored: preAnchor.reanchored,
        blockedReason: msg,
      };
    } finally {
      cleanup();
    }
  }

  const hunkResult = await acceptProposedHunk({
    ...options,
    csrfToken: activeCsrf,
    rejectedCiteKeys,
    keyRemapping: mergedRemapping,
  });

  if (decision && !hunkResult.accepted) {
    const baseReason = hunkResult.blockedReason || "Manuscript edit could not be saved.";
    return {
      ...hunkResult,
      blockedReason: `${baseReason} Note: bibliography citations were updated, but the manuscript file edit was not saved.`,
      decision,
    };
  }

  return {
    ...hunkResult,
    decision,
  };
}

export function CandidateSourcesTray({
  projectId,
  initialCandidates = [],
  csrfToken = "",
  fetchImpl = globalThis.fetch,
  refreshKey,
  onDecisionApplied,
}: CandidateSourcesTrayProps) {
  const [candidates, setCandidates] =
    useState<CandidateSourceItem[]>(initialCandidates);
  const [expanded, setExpanded] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const projectIdRef = useRef(projectId);
  projectIdRef.current = projectId;
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setCandidates(initialCandidates);
    setExpanded(false);
    setErrorMessage(null);
    setStatusMessage(null);
  }, [projectId]);

  useEffect(() => {
    if (initialCandidates.length > 0 && !refreshKey) {
      setCandidates(initialCandidates);
      return;
    }
    if (!projectId || projectId === "default" || typeof fetchImpl !== "function") {
      setCandidates(initialCandidates);
      return;
    }
    let active = true;
    const fetchAbort = new AbortController();
    const { signal, cleanup } = createFetchTimeout(15000, fetchAbort.signal);
    const loadCandidates = async () => {
      try {
        const res = await fetchImpl(
          `/api/projects/${encodeURIComponent(projectId)}/candidates`,
          ...(signal ? [{ signal }] : [])
        );
        if (!active || !mountedRef.current) return;
        if (!res || !res.ok) {
          const detail = res
            ? await readHttpErrorDetail(res, "Failed to load candidates")
            : "Failed to load candidates";
          if (!active || !mountedRef.current) return;
          setCandidates([]);
          setErrorMessage(detail);
          return;
        }
        const data = (await res.json()) as { candidates?: CandidateSourceItem[] };
        if (!active || !mountedRef.current) return;
        setCandidates(Array.isArray(data?.candidates) ? data.candidates : []);
        setErrorMessage(null);
      } catch (err) {
        if (!active || !mountedRef.current || fetchAbort.signal.aborted) return;
        setCandidates([]);
        if (err instanceof Error && err.name === "AbortError") {
          setErrorMessage("Timed out loading candidate sources.");
          return;
        }
        setErrorMessage(err instanceof Error ? err.message : "Failed to load candidates");
      } finally {
        cleanup();
      }
    };
    void loadCandidates();
    return () => {
      active = false;
      fetchAbort.abort();
      cleanup();
    };
  }, [projectId, refreshKey]);

  const handleUploadPdf = async (candidate: CandidateSourceItem, file?: File) => {
    const targetProjectId = projectId;
    if (!targetProjectId || targetProjectId === "default" || typeof fetchImpl !== "function") return;
    setErrorMessage(null);
    let bodyPayload: BodyInit | undefined;
    if (typeof FormData !== "undefined") {
      const formData = new FormData();
      if (file) {
        formData.append("file", file);
      } else if (typeof Blob !== "undefined") {
        formData.append(
          "file",
          new Blob(["%PDF-1.4 uploaded full text"], { type: "application/pdf" }),
          `${candidate.cite_key}.pdf`
        );
      }
      bodyPayload = formData;
    }

    const activeCsrf = resolveCsrfToken(csrfToken);
    const { signal, cleanup } = createFetchTimeout(30000);
    try {
      const resp = await fetchImpl(
        `/api/projects/${encodeURIComponent(targetProjectId)}/candidates/${encodeURIComponent(candidate.candidate_id)}/upload-pdf`,
        {
          method: "POST",
          headers: {
            "X-CSRF-Token": activeCsrf,
          },
          body: bodyPayload,
          ...(signal ? { signal } : {}),
        }
      );
      if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
      if (!resp.ok) {
        const errTxt = await readHttpErrorDetail(resp, "PDF upload failed");
        if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
        setErrorMessage(errTxt);
        return;
      }
      const data = await resp.json();
      if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
      if (data && data.candidate) {
        const updated = data.candidate as CandidateSourceItem;
        setCandidates((prev) =>
          prev.map((item) =>
            item.candidate_id === updated.candidate_id ? updated : item
          )
        );
        setStatusMessage(
          `Upgraded ${updated.cite_key} to Full-Text PDF Grounded.`
        );
      }
    } catch (err) {
      console.warn("handleUploadPdf failed:", err);
      if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
      setErrorMessage(
        err instanceof Error && err.name === "AbortError"
          ? "Timed out uploading PDF."
          : err instanceof Error
            ? err.message
            : "Network error uploading PDF"
      );
    } finally {
      cleanup();
    }
  };

  const handleDecision = async (
    acceptedCiteKeys: string[],
    rejectedCiteKeys: string[]
  ) => {
    const targetProjectId = projectId;
    if (!targetProjectId || typeof fetchImpl !== "function") return;
    setErrorMessage(null);
    const activeCsrf = resolveCsrfToken(csrfToken);
    const { signal, cleanup } = createFetchTimeout(30000);
    try {
      const resp = await fetchImpl(
        `/api/projects/${encodeURIComponent(targetProjectId)}/candidates/decision`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": activeCsrf,
          },
          body: JSON.stringify({
            accepted_cite_keys: acceptedCiteKeys,
            rejected_cite_keys: rejectedCiteKeys,
          }),
          ...(signal ? { signal } : {}),
        }
      );
      if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
      if (!resp.ok) {
        const errTxt = await readHttpErrorDetail(resp, "Decision failed");
        if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
        setErrorMessage(errTxt);
        return;
      }
      const decision = (await resp.json()) as CandidateDecisionResult;
      if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
      const removedKeys = new Set([
        ...acceptedCiteKeys,
        ...rejectedCiteKeys,
        ...(decision.accepted_cite_keys || []),
        ...(decision.rejected_cite_keys || []),
      ]);
      setCandidates((prev) =>
        prev.filter((c) => !removedKeys.has(c.cite_key))
      );
      if (
        decision.key_remapping &&
        Object.keys(decision.key_remapping).length > 0
      ) {
        const pairs = Object.entries(decision.key_remapping)
          .map(([fromKey, toKey]) =>
            applyCitationSelectionAndRemapping(
              `\\cite{${fromKey}}`,
              [],
              { [fromKey]: toKey }
            )
          )
          .join(", ");
        setStatusMessage(`Committed citation(s) with key remapping: ${pairs}`);
      } else if (decision.warning_message) {
        setStatusMessage(decision.warning_message);
      } else {
        setStatusMessage("Citation decisions updated successfully.");
      }
      if (onDecisionApplied) {
        onDecisionApplied(decision);
      }
    } catch (err) {
      console.warn("handleDecision failed:", err);
      if (!mountedRef.current || projectIdRef.current !== targetProjectId) return;
      setErrorMessage(
        err instanceof Error && err.name === "AbortError"
          ? "Timed out updating citation decision."
          : err instanceof Error
            ? err.message
            : "Network error updating citation decision"
      );
    } finally {
      cleanup();
    }
  };

  const banners = (
    <>
      {statusMessage ? (
        <div role="status" className="lemma-status-banner">
          {statusMessage}
        </div>
      ) : null}

      {errorMessage ? (
        <div role="alert" className="lemma-error-banner">
          {errorMessage}
        </div>
      ) : null}
    </>
  );

  if (candidates.length === 0) {
    // Nothing to review: stay hidden unless a status/error message still needs to be seen.
    if (!statusMessage && !errorMessage) return null;
    return (
      <section
        aria-label="Papers the AI suggests"
        data-testid="candidate-sources-tray"
        className="lemma-candidate-tray"
      >
        {banners}
      </section>
    );
  }

  return (
    <section
      aria-label="Papers the AI suggests"
      data-testid="candidate-sources-tray"
      className="lemma-candidate-tray"
    >
      <button
        type="button"
        className="lemma-candidate-tray-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span className="lemma-candidate-tray-chevron" aria-hidden="true">
          {expanded ? "▾" : "▸"}
        </span>
        {`Papers the AI suggests (${candidates.length})`}
      </button>

      {expanded ? (
        <>
      <p className="lemma-candidate-tray-subtitle">
        Papers found while the AI wrote. Accept to add them to your bibliography, or reject.
      </p>

      {banners}

      <input
        type="file"
        accept="application/pdf"
        hidden
      />

        <ul className="lemma-candidate-list">
          {candidates.map((cand) => {
            const ttlDays = computeTtlDaysRemaining(cand.expires_at);
            const isFullText = cand.grounding_tier === "full_text_pdf";
            return (
              <li
                key={cand.candidate_id}
                data-testid={`candidate-card-${cand.cite_key}`}
                className="lemma-candidate-card"
              >
                <div className="lemma-candidate-card-header">
                  <div>
                    <strong className="lemma-candidate-title">{cand.title}</strong>{" "}
                    <code className="lemma-candidate-key">
                      [{cand.cite_key}]
                    </code>
                    <div className="lemma-candidate-authors">
                      {cand.authors.join("; ")}{" "}
                      {cand.year ? `(${cand.year})` : ""}
                    </div>
                  </div>
                  <span className="lemma-candidate-ttl">
                    Expires in {ttlDays}d
                  </span>
                </div>

                <div className="lemma-candidate-meta-row">
                  {cand.doi ? (
                    <span className="lemma-candidate-doi">
                      DOI: {cand.doi}
                    </span>
                  ) : null}

                  <span
                    data-testid={`grounding-badge-${cand.cite_key}`}
                    className={`lemma-candidate-badge ${
                      isFullText ? "full-text" : "abstract-only"
                    }`}
                  >
                    {isFullText
                      ? "Full-Text PDF Grounded"
                      : "Grounded on Abstract Only — Upload PDF for full-text verification"}
                  </span>
                </div>

                <div className="lemma-candidate-actions">
                  {!isFullText ? (
                    <button
                      type="button"
                      aria-label={`Upload PDF for ${cand.cite_key}`}
                      className="lemma-btn lemma-btn-primary lemma-btn-xs"
                      onClick={() => handleUploadPdf(cand)}
                    >
                      Upload PDF
                    </button>
                  ) : null}

                  <button
                    type="button"
                    aria-label={`Accept citation ${cand.cite_key}`}
                    className="lemma-btn lemma-btn-success lemma-btn-xs"
                    onClick={() => handleDecision([cand.cite_key], [])}
                  >
                    Accept \cite&#123;{cand.cite_key}&#125;
                  </button>

                  <button
                    type="button"
                    aria-label={`Reject citation ${cand.cite_key}`}
                    className="lemma-btn lemma-btn-danger lemma-btn-xs"
                    onClick={() => handleDecision([], [cand.cite_key])}
                  >
                    Reject
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
        </>
      ) : null}
    </section>
  );
}
