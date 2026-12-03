import React, { useState, useEffect, useRef, useMemo } from "react";
import { EditorState } from "@codemirror/state";
import { EditorView, lineNumbers } from "@codemirror/view";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { tags } from "@lezer/highlight";
import { latex } from "codemirror-lang-latex";
import { findHeadingLineAtOrAboveBy } from "../utils/headingLine";
import type { BibEntry } from "../utils/bibParser";
import { citationAutocompleteExtension } from "./citationAutocomplete";
import { cancelFlash, flashLine, flashLineExtension } from "./flashLine";
import { applyEditorSearch, editorSearchExtension, findTextMatches } from "./editorSearch";
import { PaneFindBar } from "./PaneFindBar";
import {
  type DiffHunkActions,
  type ProposedHunkItem,
  acceptProposedHunk,
  createFetchTimeout,
  encodeProjectFileUrl,
  inlineDiffExtension,
  normalizeFilePath,
  normalizeLineEndings,
  readHttpErrorDetail,
  rejectProposedHunk,
  removeDiffHunkEffect,
  resolveCsrfToken,
  setDiffHunksEffect,
} from "./DiffExtension";

const latexHighlightStyle = HighlightStyle.define([
  { tag: tags.keyword, color: "var(--syntax-command)" },
  { tag: tags.heading, color: "var(--syntax-command)" },
  { tag: tags.operator, color: "var(--text-secondary)" },
  { tag: tags.comment, color: "var(--text-dim)", fontStyle: "italic" },
  { tag: tags.string, color: "var(--syntax-string)" },
  { tag: tags.className, color: "var(--accent-cyan)" },
  { tag: tags.bracket, color: "var(--text-secondary)" },
  { tag: tags.processingInstruction, color: "var(--syntax-math)" },
  { tag: tags.variableName, color: "var(--syntax-command)" },
]);

export interface LatexDiagnosticItem {
  severity: "error" | "warning" | "typesetting";
  file_path: string;
  line: number | null;
  message: string;
  context_lines: string;
  missing_package?: string | null;
}

export interface EditorSelection {
  text: string;
  startLine: number;
  endLine: number;
}

export interface EditorContextSnapshot {
  filePath: string;
  content: string;
  cursorLine: number;
  selection: EditorSelection | null;
}

export interface LatexEditorProps {
  projectId: string;
  filePath: string;
  initialContent: string;
  initialEtag: string | null;
  // Path that initialContent/initialEtag belong to. While it differs from filePath the new file is still loading,
  // so its content is not applied and pending jumps wait. Omit when content always matches filePath.
  contentFilePath?: string | null;
  // Unsaved text the parent kept for this file (shown instead of initialContent and still counted as dirty).
  draftContent?: string | null;
  // Bump to force-reload initialContent into the editor, discarding unsaved text.
  reloadKey?: number;
  cursorLine?: number;
  jumpNonce?: number;
  // The editor was mounted by a jump request (e.g. from Review Studio): flash on that first jump too.
  flashOnMount?: boolean;
  // Snap this jump to the closest sectioning heading at or above cursorLine (PDF double-click jumps).
  snapToHeading?: boolean;
  diagnostics?: LatexDiagnosticItem[];
  proposedHunks?: ProposedHunkItem[];
  csrfToken?: string;
  onForwardSync?: (filePath: string, line: number) => void;
  onSaveSuccess?: (newEtag: string, content: string) => void;
  onTriggerCompile?: () => void;
  onProposeHunk?: (hunk: ProposedHunkItem) => void;
  // A proposed hunk was accepted or rejected in the editor.
  onHunkResolved?: (hunkId: string) => void;
  onHunkAccepted?: (hunk: ProposedHunkItem) => void;
  onDirtyChange?: (filePath: string, content: string | null) => void;
  onEditorContext?: (snapshot: EditorContextSnapshot) => void;
  enqueueFileMutation?: (targetFilePath: string, task: () => Promise<unknown>) => Promise<unknown>;
  pdfAvailable?: boolean;
  readOnly?: boolean;
  // Shown for a Zotero-linked bibliography: locks manual editing and shows the Zotero sync banner.
  zoteroSynced?: boolean;
  onZoteroSync?: () => void;
  onZoteroDisconnect?: () => void;
  zoteroSyncBusy?: boolean;
  zoteroDisconnectBusy?: boolean;
  zoteroSyncDisabledReason?: string | null;
  zoteroSyncStatus?: string | null;
  bibEntries?: BibEntry[];
}

export function LatexEditor({
  projectId,
  filePath,
  initialContent,
  initialEtag,
  contentFilePath,
  draftContent,
  reloadKey,
  cursorLine = 1,
  jumpNonce,
  flashOnMount = false,
  snapToHeading = false,
  proposedHunks = [],
  csrfToken = "",
  onForwardSync,
  onSaveSuccess,
  onTriggerCompile,
  onHunkResolved,
  onHunkAccepted,
  onDirtyChange,
  onEditorContext,
  enqueueFileMutation: enqueueFileMutationProp,
  pdfAvailable = true,
  readOnly = false,
  zoteroSynced = false,
  onZoteroSync,
  onZoteroDisconnect,
  zoteroSyncBusy = false,
  zoteroDisconnectBusy = false,
  zoteroSyncDisabledReason = null,
  zoteroSyncStatus = null,
  bibEntries = [],
}: LatexEditorProps): React.ReactElement {
  const normalizedInitial = normalizeLineEndings(initialContent);
  const normalizedDraft = draftContent != null ? normalizeLineEndings(draftContent) : undefined;
  const [content, setContent] = useState<string>(normalizedDraft ?? normalizedInitial);
  const [etag, setEtag] = useState<string | null>(initialEtag);
  const [activeLine, setActiveLine] = useState<number>(cursorLine);
  const [selectedRange, setSelectedRange] = useState<{
    text: string;
    startLine: number;
    endLine: number;
  } | null>(null);
  const [conflictState, setConflictState] = useState<{
    currentEtag: string;
    serverContent: string;
  } | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  const isZoteroSynced = Boolean(zoteroSynced || onZoteroSync || onZoteroDisconnect);
  const effectiveReadOnly = readOnly || isZoteroSynced;
  const editorContainerRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const projectIdRef = useRef(projectId);
  projectIdRef.current = projectId;
  const filePathRef = useRef(filePath);
  filePathRef.current = filePath;
  const csrfTokenRef = useRef(csrfToken);
  csrfTokenRef.current = csrfToken;
  const readOnlyRef = useRef(effectiveReadOnly);
  readOnlyRef.current = effectiveReadOnly;
  const bibEntriesRef = useRef<BibEntry[]>(bibEntries);
  bibEntriesRef.current = bibEntries;
  const onDirtyChangeRef = useRef(onDirtyChange);
  onDirtyChangeRef.current = onDirtyChange;
  const onEditorContextRef = useRef(onEditorContext);
  onEditorContextRef.current = onEditorContext;
  const onForwardSyncRef = useRef(onForwardSync);
  onForwardSyncRef.current = onForwardSync;
  const pdfAvailableRef = useRef(pdfAvailable);
  pdfAvailableRef.current = pdfAvailable;
  const etagRef = useRef(etag);
  etagRef.current = etag;
  const onHunkResolvedRef = useRef(onHunkResolved);
  onHunkResolvedRef.current = onHunkResolved;
  const onSaveSuccessRef = useRef(onSaveSuccess);
  onSaveSuccessRef.current = onSaveSuccess;
  const onHunkAcceptedRef = useRef(onHunkAccepted);
  onHunkAcceptedRef.current = onHunkAccepted;
  const enqueueFileMutationPropRef = useRef(enqueueFileMutationProp);
  enqueueFileMutationPropRef.current = enqueueFileMutationProp;
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const normalizedFilePath = normalizeFilePath(filePath);
  // A hunk for another file would be anchored and saved against this file's buffer.
  const fileHunks = proposedHunks.filter(
    (h) => normalizeFilePath(h.file_path) === normalizedFilePath
  );
  // True while the editor applies content loaded from props, so those updates are not reported as user edits.
  // The first applied jump is the mount: scroll but do not flash (unless a jump request mounted the editor).
  const isInitialJumpRef = useRef(!flashOnMount);
  const appliedJumpRef = useRef<string | null>(null);
  const programmaticLoadRef = useRef(false);
  const mutatingFilePathRef = useRef<string | null>(null);
  const mutatingFilesRef = useRef<Set<string>>(new Set());
  const localFileMutationQueuesRef = useRef<Map<string, Promise<unknown>>>(new Map());
  const savedContentRef = useRef(normalizedInitial);
  const latestDocRef = useRef(normalizedDraft ?? normalizedInitial);
  const isDirtyRef = useRef(
    normalizedDraft != null && normalizedDraft !== normalizedInitial
  );
  const draftContentRef = useRef(draftContent);
  draftContentRef.current = draftContent;
  const contentReady =
    contentFilePath === undefined ||
    normalizeFilePath(contentFilePath || "") === normalizedFilePath;
  const contentReadyRef = useRef(contentReady);
  contentReadyRef.current = contentReady;
  const loadedProjectIdRef = useRef(projectId);
  const loadedFilePathRef = useRef(filePath);

  function enqueueFileMutation<T>(
    targetProjectId: string,
    targetFilePath: string,
    task: () => Promise<T>
  ): Promise<T> {
    const fileKey = `${targetProjectId}:${normalizeFilePath(targetFilePath)}`;
    const runTask = async () => {
      mutatingFilesRef.current.add(fileKey);
      mutatingFilePathRef.current = fileKey;
      try {
        return await task();
      } finally {
        mutatingFilesRef.current.delete(fileKey);
        if (mutatingFilePathRef.current === fileKey) {
          const remaining = mutatingFilesRef.current.values().next().value;
          mutatingFilePathRef.current = remaining ?? null;
        }
      }
    };
    if (enqueueFileMutationPropRef.current) {
      return enqueueFileMutationPropRef.current(targetFilePath, runTask) as Promise<T>;
    }
    const prev = localFileMutationQueuesRef.current.get(fileKey) ?? Promise.resolve();
    const run = prev.then(runTask);
    const tail = run.catch(() => undefined);
    localFileMutationQueuesRef.current.set(fileKey, tail);
    tail.finally(() => {
      if (localFileMutationQueuesRef.current.get(fileKey) === tail) {
        localFileMutationQueuesRef.current.delete(fileKey);
      }
    });
    return run;
  }

  useEffect(() => {
    if (!contentReady) return;
    onEditorContextRef.current?.({
      filePath,
      content,
      cursorLine: activeLine,
      selection: selectedRange,
    });
  }, [contentReady, filePath, content, activeLine, selectedRange]);

  const [savingFileKey, setSavingFileKey] = useState<string | null>(null);
  const [searchOpen, setSearchOpen] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [searchCaseSensitive, setSearchCaseSensitive] = useState<boolean>(false);
  const [searchMatchIndex, setSearchMatchIndex] = useState<number>(0);
  const [searchFocusNonce, setSearchFocusNonce] = useState<number>(0);
  const shouldScrollSearchRef = useRef<boolean>(false);

  const searchMatches = useMemo(
    () => (searchOpen ? findTextMatches(content, searchQuery, searchCaseSensitive) : []),
    [searchOpen, content, searchQuery, searchCaseSensitive]
  );
  const activeSearchIndex =
    searchMatches.length === 0 ? 0 : Math.min(searchMatchIndex, searchMatches.length - 1);

  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    applyEditorSearch(
      view,
      searchOpen ? searchMatches : [],
      activeSearchIndex,
      searchOpen && shouldScrollSearchRef.current
    );
    shouldScrollSearchRef.current = false;
  }, [searchOpen, searchMatches, activeSearchIndex, filePath]);

  useEffect(() => {
    setSaveError(null);
    setConflictState(null);
  }, [projectId, filePath]);

  useEffect(() => {
    const switchedFile =
      loadedProjectIdRef.current !== projectId || loadedFilePathRef.current !== filePath;
    loadedProjectIdRef.current = projectId;
    loadedFilePathRef.current = filePath;
    // A file switch leaves the previous file's buffer dirty in the parent; this editor now shows a different file.
    if (switchedFile) isDirtyRef.current = false;
    // The new file's content is still loading: keep what is shown rather than flashing the wrong file's text.
    if (!contentReady) return;
    const normInit = normalizeLineEndings(initialContent);
    const rawDraft = draftContentRef.current;
    const normDraft = rawDraft != null ? normalizeLineEndings(rawDraft) : undefined;
    const nextText = normDraft ?? normInit;
    const nextDirty = normDraft != null && normDraft !== normInit;
    setContent(nextText);
    setEtag(initialEtag);
    etagRef.current = initialEtag;
    savedContentRef.current = normInit;
    latestDocRef.current = nextText;
    // Reloading the same file from disk clears its dirty entry in the parent.
    if (isDirtyRef.current && !nextDirty) onDirtyChangeRef.current?.(filePath, null);
    isDirtyRef.current = nextDirty;
    if (viewRef.current && viewRef.current.state.doc.toString() !== nextText) {
      programmaticLoadRef.current = true;
      try {
        viewRef.current.dispatch({
          changes: { from: 0, to: viewRef.current.state.doc.length, insert: nextText },
        });
      } finally {
        programmaticLoadRef.current = false;
      }
    }
  }, [projectId, filePath, initialContent, initialEtag, contentReady, reloadKey]);

  useEffect(() => {
    if (viewRef.current) {
      viewRef.current.dispatch({
        effects: setDiffHunksEffect.of(fileHunks),
      });
    }
  }, [proposedHunks, filePath]);

  useEffect(() => {
    if (!editorContainerRef.current) return;
    const isMac = typeof navigator !== "undefined" && /mac/i.test(navigator.platform);
    const hunkActions: DiffHunkActions = {
      onAccept: async (view, hunk, choice) => {
        const targetProjectId = projectId;
        const targetFilePath = filePath;
        return enqueueFileMutation(targetProjectId, targetFilePath, async () => {
          if (
            !mountedRef.current ||
            projectIdRef.current !== targetProjectId ||
            filePathRef.current !== targetFilePath ||
            viewRef.current !== view
          ) {
            return "File changed before edit could be applied.";
          }
          if (!contentReadyRef.current) {
            return "File is still loading; please wait before applying edits.";
          }
          if (readOnlyRef.current) return "The editor is read-only right now.";

          const result = await acceptProposedHunk({
            view,
            currentEtag: etagRef.current,
            hunk,
            projectId: targetProjectId,
            csrfToken: resolveCsrfToken(csrfTokenRef.current),
            allowUnknownCitations: choice.allowUnknownCitations,
            rejectedCiteKeys: choice.rejectedCiteKeys,
            runProgrammaticDispatch: (apply) => {
              programmaticLoadRef.current = true;
              try {
                apply();
              } finally {
                programmaticLoadRef.current = false;
              }
            },
          });
          if (!result.accepted) {
            if (
              mountedRef.current &&
              projectIdRef.current === targetProjectId &&
              filePathRef.current === targetFilePath
            ) {
              if (
                result.conflict &&
                typeof result.conflictCurrentEtag === "string" &&
                typeof result.conflictServerContent === "string"
              ) {
                setConflictState({
                  currentEtag: result.conflictCurrentEtag,
                  serverContent: result.conflictServerContent,
                });
              }
              if (result.newEtag) {
                etagRef.current = result.newEtag;
                setEtag(result.newEtag);
              }
            }
            return result.blockedReason || "Could not apply this edit.";
          }
          if (!mountedRef.current || projectIdRef.current !== targetProjectId) {
            return null;
          }
          if (filePathRef.current !== targetFilePath) {
            onDirtyChangeRef.current?.(targetFilePath, null);
            onHunkAcceptedRef.current?.(hunk);
            onHunkResolvedRef.current?.(hunk.hunk_id);
            return null;
          }
          // The accepted buffer was saved to disk, so it is the new clean baseline.
          const saved = view.state.doc.toString();
          const activeView = viewRef.current;
          if (activeView && activeView !== view) {
            programmaticLoadRef.current = true;
            try {
              activeView.dispatch({
                ...(activeView.state.doc.toString() !== saved
                  ? { changes: { from: 0, to: activeView.state.doc.length, insert: saved } }
                  : {}),
                effects: removeDiffHunkEffect.of(hunk.hunk_id),
              });
            } finally {
              programmaticLoadRef.current = false;
            }
          }
          savedContentRef.current = saved;
          latestDocRef.current = saved;
          setContent(saved);
          if (result.newEtag) {
            etagRef.current = result.newEtag;
            setEtag(result.newEtag);
          }
          if (isDirtyRef.current || draftContentRef.current != null) {
            isDirtyRef.current = false;
            onDirtyChangeRef.current?.(targetFilePath, null);
          }
          if (result.newEtag) onSaveSuccessRef.current?.(result.newEtag, saved);
          onHunkAcceptedRef.current?.(hunk);
          onHunkResolvedRef.current?.(hunk.hunk_id);
          return null;
        });
      },
      onReject: (view, hunk) => {
        rejectProposedHunk(view, hunk.hunk_id);
        onHunkResolvedRef.current?.(hunk.hunk_id);
      },
    };
    const isCurrentFileLocked = () =>
      readOnlyRef.current ||
      !contentReadyRef.current ||
      mutatingFilesRef.current.has(
        `${projectIdRef.current}:${normalizeFilePath(filePathRef.current)}`
      );
    const state = EditorState.create({
      doc: latestDocRef.current,
      extensions: [
        lineNumbers(),
        EditorView.lineWrapping,
        EditorState.transactionFilter.of((tr) =>
          isCurrentFileLocked() &&
          tr.docChanged &&
          !programmaticLoadRef.current
            ? []
            : tr
        ),
        latex({ enableAutocomplete: false, enableLinting: false }),
        syntaxHighlighting(latexHighlightStyle),
        citationAutocompleteExtension(
          () => bibEntriesRef.current,
          () => readOnlyRef.current || filePath.toLowerCase().endsWith(".bib")
        ),
        inlineDiffExtension(fileHunks, hunkActions),
        flashLineExtension(),
        editorSearchExtension(),
        EditorView.theme({
          "&": { backgroundColor: "transparent", color: "var(--text-primary)" },
          ".cm-content": { caretColor: "var(--text-primary)" },
          ".cm-cursor, .cm-dropCursor": { borderLeftColor: "var(--text-primary)" },
          ".cm-gutters": {
            backgroundColor: "transparent",
            color: "var(--text-dim)",
            border: "none",
          },
          ".cm-activeLineGutter": { backgroundColor: "transparent", color: "var(--text-secondary)" },
          ".cm-activeLine": { backgroundColor: "rgba(255, 255, 255, 0.035)" },
          "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, .cm-content ::selection": {
            backgroundColor: "rgba(255, 255, 255, 0.14)",
          },
          ".cm-lineNumbers .cm-gutterElement": { padding: "0 12px 0 16px" },
          ".cm-tooltip.cm-tooltip-autocomplete": {
            backgroundColor: "var(--bg-elevated)",
            border: "1px solid var(--border-color)",
            borderRadius: "8px",
            boxShadow: "0 10px 28px rgba(0, 0, 0, 0.45)",
            overflow: "hidden",
            fontFamily: "var(--font-sans, system-ui, sans-serif)",
          },
          ".cm-tooltip-autocomplete > ul": {
            maxHeight: "240px",
            minWidth: "280px",
            maxWidth: "520px",
          },
          ".cm-tooltip-autocomplete > ul > li": {
            padding: "6px 10px",
            display: "flex",
            alignItems: "baseline",
            gap: "8px",
            color: "var(--text-primary)",
          },
          ".cm-tooltip-autocomplete > ul > li[aria-selected]": {
            backgroundColor: "var(--bg-hover)",
            color: "var(--text-primary)",
          },
          ".cm-tooltip-autocomplete .cm-completionLabel": {
            fontFamily: "var(--font-mono, monospace)",
            fontSize: "12.5px",
            color: "var(--syntax-command)",
            flexShrink: 0,
          },
          ".cm-tooltip-autocomplete .cm-completionDetail": {
            fontSize: "12px",
            color: "var(--text-muted)",
            fontStyle: "normal",
            marginLeft: "4px",
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
          },
        }, { dark: true }),
        EditorView.domEventHandlers({
          mousedown(event: MouseEvent, view: EditorView) {
            const modifier = isMac ? event.metaKey : event.ctrlKey;
            if (!modifier || event.button !== 0 || !pdfAvailableRef.current) return false;
            const pos = view.posAtCoords({ x: event.clientX, y: event.clientY });
            if (pos === null) return false;
            event.preventDefault();
            onForwardSyncRef.current?.(filePath, view.state.doc.lineAt(pos).number);
            return true;
          },
        }),
        EditorView.updateListener.of((update: any) => {
          if (update.docChanged) {
            if (isCurrentFileLocked() && !programmaticLoadRef.current) {
              return;
            }
            const nextContent = update.state.doc.toString();
            latestDocRef.current = nextContent;
            setContent(nextContent);
            if (!programmaticLoadRef.current) {
              if (nextContent !== savedContentRef.current) {
                isDirtyRef.current = true;
                onDirtyChangeRef.current?.(filePath, nextContent);
              } else if (isDirtyRef.current) {
                isDirtyRef.current = false;
                onDirtyChangeRef.current?.(filePath, null);
              }
            }
          }
          if (update.selectionSet || update.docChanged) {
            const head = update.state.selection.main.head;
            const line = update.state.doc.lineAt(head).number;
            setActiveLine(line);

            const { from, to } = update.state.selection.main;
            if (to > from) {
              const text = update.state.sliceDoc(from, to);
              if (text.trim().length > 0) {
                const startLine = update.state.doc.lineAt(from).number;
                const endLine = update.state.doc.lineAt(to).number;
                setSelectedRange({ text, startLine, endLine });
              } else {
                setSelectedRange(null);
              }
            } else {
              setSelectedRange(null);
            }
          }
        }),
      ],
    });
    const view = new EditorView({
      state,
      parent: editorContainerRef.current,
    });
    viewRef.current = view;
    return () => {
      cancelFlash(view);
      view.destroy();
      if (viewRef.current === view) viewRef.current = null;
    };
  }, [projectId, filePath]);

  // Apply a jump (scroll + select + flash) once, and only after the target file's content is loaded.
  useEffect(() => {
    if (!contentReady || !viewRef.current || cursorLine <= 0) return;
    const jumpKey = `${cursorLine}:${jumpNonce ?? 0}:${snapToHeading ? 1 : 0}`;
    if (appliedJumpRef.current === jumpKey) return;
    appliedJumpRef.current = jumpKey;
    const doc = viewRef.current.state.doc;
    const clampedLine = Math.min(Math.max(1, cursorLine), doc.lines);
    const targetLine = snapToHeading ? findHeadingLineAtOrAboveBy((n) => doc.line(n).text, doc.lines, clampedLine) : clampedLine;
    const lineObj = doc.line(targetLine);
    viewRef.current.dispatch({
      selection: { anchor: lineObj.from, head: lineObj.from },
      effects: EditorView.scrollIntoView(lineObj.from, { y: "start" }),
    });
    if (!isInitialJumpRef.current) flashLine(viewRef.current, targetLine);
    isInitialJumpRef.current = false;
  }, [cursorLine, jumpNonce, snapToHeading, contentReady]);

  const handleSave = async (compileAfter = false) => {
    const targetProjectId = projectId;
    const targetFilePath = filePath;
    const targetKey = `${targetProjectId}:${normalizeFilePath(targetFilePath)}`;
    if (savingFileKey === targetKey || !contentReadyRef.current || effectiveReadOnly) return;
    setSavingFileKey(targetKey);
    setSaveError(null);
    try {
      await enqueueFileMutation(targetProjectId, targetFilePath, async () => {
        if (
          !mountedRef.current ||
          projectIdRef.current !== targetProjectId ||
          filePathRef.current !== targetFilePath ||
          !contentReadyRef.current ||
          readOnlyRef.current
        ) {
          return;
        }
        const saveText = latestDocRef.current;
        const activeCsrf = resolveCsrfToken(csrfTokenRef.current);
        const { signal, cleanup } = createFetchTimeout(30000);
        try {
          const res = await fetch(encodeProjectFileUrl(targetProjectId, targetFilePath), {
            method: "PUT",
            headers: {
              "Content-Type": "application/json",
              "X-CSRF-Token": activeCsrf,
            },
            body: JSON.stringify({
              content: saveText,
              expected_etag: etagRef.current,
            }),
            ...(signal ? { signal } : {}),
          });

          if (!mountedRef.current) return;
          const stillCurrent =
            projectIdRef.current === targetProjectId &&
            filePathRef.current === targetFilePath;

          if (res.status === 409) {
            if (!stillCurrent) return;
            const conflictData = await res.json().catch((err) => {
              console.warn("Failed to parse 409 conflict payload:", err);
              return null;
            });
            if (!mountedRef.current) return;
            if (
              conflictData &&
              typeof conflictData.current_etag === "string" &&
              typeof conflictData.server_content === "string"
            ) {
              setConflictState({
                currentEtag: conflictData.current_etag,
                serverContent: conflictData.server_content,
              });
            } else {
              setSaveError("File was modified on disk (HTTP 409).");
            }
            return;
          }

          if (!res.ok) {
            const detail = await readHttpErrorDetail(res, "Failed to save file");
            console.warn("Save file failed:", res.status, detail);
            if (mountedRef.current && stillCurrent) setSaveError(detail);
            return;
          }

          const data = await res.json().catch((err) => {
            console.warn("Failed to parse save JSON response:", err);
            return null;
          });
          if (!mountedRef.current) return;
          if (!stillCurrent) {
            if (projectIdRef.current === targetProjectId) {
              onDirtyChangeRef.current?.(targetFilePath, null);
            }
            return;
          }
          const nextEtag = data && typeof data.etag === "string" ? data.etag : null;
          if (nextEtag) {
            etagRef.current = nextEtag;
            setEtag(nextEtag);
          }
          savedContentRef.current = saveText;
          latestDocRef.current = saveText;
          setContent(saveText);
          if (viewRef.current && viewRef.current.state.doc.toString() !== saveText) {
            programmaticLoadRef.current = true;
            try {
              viewRef.current.dispatch({
                changes: { from: 0, to: viewRef.current.state.doc.length, insert: saveText },
              });
            } finally {
              programmaticLoadRef.current = false;
            }
          }
          if (isDirtyRef.current || draftContentRef.current != null) {
            isDirtyRef.current = false;
            onDirtyChangeRef.current?.(targetFilePath, null);
          }
          if (nextEtag && onSaveSuccessRef.current) onSaveSuccessRef.current(nextEtag, saveText);
          if (compileAfter && onTriggerCompile) onTriggerCompile();
        } catch (err) {
          const msg =
            err instanceof Error && err.name === "AbortError"
              ? "Timed out while saving file."
              : err instanceof Error
                ? err.message
                : "Network error while saving file.";
          console.warn("handleSave failed:", err);
          if (
            mountedRef.current &&
            projectIdRef.current === targetProjectId &&
            filePathRef.current === targetFilePath
          ) {
            setSaveError(msg);
          }
        } finally {
          cleanup();
        }
      });
    } finally {
      if (mountedRef.current) {
        setSavingFileKey((curr) => (curr === targetKey ? null : curr));
      }
    }
  };

  const openSearch = () => {
    if (
      !searchOpen &&
      selectedRange &&
      !selectedRange.text.includes("\n") &&
      selectedRange.text.length <= 120
    ) {
      setSearchQuery(selectedRange.text);
      setSearchMatchIndex(0);
      shouldScrollSearchRef.current = true;
    }
    setSearchOpen(true);
    setSearchFocusNonce((n) => n + 1);
  };

  const closeSearch = () => {
    setSearchOpen(false);
    viewRef.current?.focus();
  };

  const stepSearchMatch = (delta: number) => {
    if (searchMatches.length === 0) return;
    shouldScrollSearchRef.current = true;
    setSearchMatchIndex((idx) => {
      const len = searchMatches.length;
      return (((idx + delta) % len) + len) % len;
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if ((e.metaKey || e.ctrlKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "f") {
      e.preventDefault();
      e.stopPropagation();
      openSearch();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      handleSave(true);
    }
  };

  const zoteroBannerDescId = "lemma-zotero-sync-banner-desc";

  return (
    <div className="lemma-latex-editor" onKeyDown={handleKeyDown}>
      <div className="lemma-editor-toolbar">
        <span className="lemma-active-filename">{filePath}</span>
        <div className="lemma-editor-actions">
          <button
            type="button"
            className="lemma-btn lemma-btn-secondary lemma-btn-small"
            aria-label="Save"
            disabled={effectiveReadOnly || undefined}
            title={isZoteroSynced ? "Manual editing is locked while this file is Zotero synced" : undefined}
            onClick={() => handleSave(false)}
          >
            Save
          </button>
          <button
            type="button"
            className="lemma-btn lemma-btn-secondary lemma-btn-xs"
            aria-label="Find in editor"
            title="Find in editor (Cmd/Ctrl+F)"
            onClick={openSearch}
          >
            Find
          </button>
          <button
            type="button"
            className="lemma-btn lemma-btn-secondary lemma-btn-xs"
            aria-label="Show in PDF"
            disabled={!pdfAvailable}
            title={pdfAvailable ? "Show in PDF (Cmd/Ctrl+Click)" : "Compile first"}
            onClick={() => {
              if (onForwardSync) {
                onForwardSync(filePath, activeLine);
              }
            }}
          >
            Show in PDF
          </button>
        </div>
      </div>

      {searchOpen && (
        <PaneFindBar
          paneLabel="Editor"
          query={searchQuery}
          onQueryChange={(q) => {
            shouldScrollSearchRef.current = true;
            setSearchQuery(q);
            setSearchMatchIndex(0);
          }}
          caseSensitive={searchCaseSensitive}
          onToggleCaseSensitive={() => {
            shouldScrollSearchRef.current = true;
            setSearchCaseSensitive((c) => !c);
            setSearchMatchIndex(0);
          }}
          matchCount={searchMatches.length}
          activeIndex={activeSearchIndex}
          onNext={() => stepSearchMatch(1)}
          onPrev={() => stepSearchMatch(-1)}
          onClose={closeSearch}
          focusNonce={searchFocusNonce}
          placeholder="Find in file..."
        />
      )}

      {isZoteroSynced && (
        <div
          className="lemma-zotero-sync-banner"
          data-testid="zotero-sync-banner"
        >
          <div className="lemma-zotero-sync-banner-header">
            <span id={zoteroBannerDescId} className="lemma-zotero-sync-banner-text">
              This file is Zotero synced — manual editing is locked.
            </span>
            {zoteroSyncStatus && (
              <span className="lemma-editor-sync-status" role="status" title={zoteroSyncStatus}>
                {zoteroSyncStatus}
              </span>
            )}
          </div>
          <div className="lemma-zotero-sync-banner-actions">
            <button
              type="button"
              className="lemma-btn lemma-btn-secondary lemma-btn-xs"
              disabled={(zoteroSyncBusy || zoteroDisconnectBusy || !onZoteroDisconnect) || undefined}
              onClick={onZoteroDisconnect}
            >
              {zoteroDisconnectBusy ? "Disconnecting…" : "Disconnect Zotero"}
            </button>
            <button
              type="button"
              className="lemma-btn lemma-btn-primary lemma-btn-xs"
              disabled={(zoteroSyncBusy || zoteroDisconnectBusy || Boolean(zoteroSyncDisabledReason) || !onZoteroSync) || undefined}
              title={zoteroSyncDisabledReason || "Pull new and changed entries from the linked Zotero collection"}
              onClick={onZoteroSync}
            >
              {zoteroSyncBusy ? "Syncing…" : "Sync"}
            </button>
          </div>
        </div>
      )}

      {saveError && (
        <div
          className="lemma-error-banner lemma-editor-save-error"
          role="alert"
          data-testid="editor-save-error"
        >
          <span>{saveError}</span>
          <button
            type="button"
            className="lemma-btn lemma-btn-secondary lemma-btn-xs"
            aria-label="Dismiss save error"
            onClick={() => setSaveError(null)}
          >
            ×
          </button>
        </div>
      )}

      <div
        ref={editorContainerRef}
        className="lemma-cm6-host"
        data-testid="codemirror-container"
        data-readonly={effectiveReadOnly ? "true" : undefined}
        role="region"
        aria-label={`LaTeX Source Editor (${filePath})`}
        aria-readonly={effectiveReadOnly ? "true" : undefined}
        aria-describedby={isZoteroSynced ? zoteroBannerDescId : undefined}
      />

      {conflictState && (
        <div
          role="dialog"
          aria-label="ETag Conflict"
          className="lemma-etag-conflict-modal"
        >
          <h3>File Modified on Disk</h3>
          <p>
            This file was modified on disk outside the editor. Reload from disk or review changes before overwriting.
          </p>
          <div className="lemma-conflict-actions">
            <button
              type="button"
              className="lemma-btn lemma-btn-primary"
              aria-label="Reload from Disk"
              onClick={() => {
                const srv = normalizeLineEndings(conflictState.serverContent);
                const nextEtag = conflictState.currentEtag;
                setContent(srv);
                setEtag(nextEtag);
                etagRef.current = nextEtag;
                savedContentRef.current = srv;
                latestDocRef.current = srv;
                if (isDirtyRef.current) {
                  isDirtyRef.current = false;
                  onDirtyChangeRef.current?.(filePath, null);
                }
                if (viewRef.current) {
                  programmaticLoadRef.current = true;
                  try {
                    viewRef.current.dispatch({
                      changes: { from: 0, to: viewRef.current.state.doc.length, insert: srv },
                    });
                  } finally {
                    programmaticLoadRef.current = false;
                  }
                }
                onSaveSuccessRef.current?.(nextEtag, srv);
                setSaveError(null);
                setConflictState(null);
              }}
            >
              Reload from Disk
            </button>
            <button
              type="button"
              className="lemma-btn lemma-btn-secondary"
              aria-label="Keep Local Draft"
              onClick={() => {
                // Adopt the latest server etag so the user can force save their draft
                etagRef.current = conflictState.currentEtag;
                setEtag(conflictState.currentEtag);
                setConflictState(null);
              }}
            >
              Keep Local Draft
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default LatexEditor;
