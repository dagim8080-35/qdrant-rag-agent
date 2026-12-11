"use client";

import React, { useRef, useState } from "react";
import type { AssistantMode, FileItem, StatusResponse } from "@/lib/types";

interface SidebarProps {
  mode: AssistantMode;
  onModeChange: (mode: AssistantMode) => void;
  status: StatusResponse | null;
  statusError: string | null;
  files: FileItem[];
  busy: boolean;
  notice: { text: string; kind: "ok" | "err" | "" };
  onRefresh: () => void;
  onUpload: (files: FileList) => void;
  onDeleteFile: (name: string) => void;
  onIngest: (rebuild: boolean) => void;
  onNewChat: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function Sidebar({
  mode,
  onModeChange,
  status,
  statusError,
  files,
  busy,
  notice,
  onRefresh,
  onUpload,
  onDeleteFile,
  onIngest,
  onNewChat,
}: SidebarProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const badge = (() => {
    if (statusError) return { label: "Disconnected", cls: "badge badge-err" };
    if (!status) return { label: "Checking…", cls: "badge badge-muted" };
    if (status.collection_exists && status.points_count > 0) {
      return { label: "Ready", cls: "badge badge-ok" };
    }
    return { label: "Not Ingested", cls: "badge badge-warn" };
  })();

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">Q</div>
        <div>
          <h1>Qdrant RAG</h1>
          <p className="subtitle">Next.js · LlamaIndex · Gemini</p>
        </div>
        <span className={badge.cls}>{badge.label}</span>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2>Assistant Mode</h2>
        </div>
        <div className="mode-toggle" role="radiogroup" aria-label="Assistant mode">
          <button
            type="button"
            className={mode === "agent" ? "mode-btn active" : "mode-btn"}
            onClick={() => onModeChange("agent")}
          >
            Agent (Tools + RAG)
          </button>
          <button
            type="button"
            className={mode === "rag" ? "mode-btn active" : "mode-btn"}
            onClick={() => onModeChange("rag")}
          >
            Direct RAG Chat
          </button>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2>External Storage</h2>
          <button
            type="button"
            className="btn-ghost"
            onClick={onRefresh}
            disabled={busy}
          >
            Refresh
          </button>
        </div>
        <dl className="stats-grid">
          <div>
            <dt>Collection</dt>
            <dd>{status?.collection_name ?? "—"}</dd>
          </div>
          <div>
            <dt>Vectors</dt>
            <dd>{status ? String(status.points_count) : "—"}</dd>
          </div>
          <div>
            <dt>Chat Model</dt>
            <dd>{status?.llm_model ?? "—"}</dd>
          </div>
          <div>
            <dt>Embeddings</dt>
            <dd>{status?.embed_model ?? "—"}</dd>
          </div>
        </dl>
        <p className="target-url" title={status?.target ?? statusError ?? ""}>
          {statusError ? statusError : status?.target ?? "—"}
        </p>
      </section>

      <section className="panel panel-files">
        <div className="panel-header">
          <h2>Documents ({files.length})</h2>
        </div>

        <label
          className={dragOver ? "dropzone drag-over" : "dropzone"}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            if (e.dataTransfer.files.length > 0) {
              onUpload(e.dataTransfer.files);
            }
          }}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.txt,.md,.markdown,.docx"
            hidden
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUpload(e.target.files);
                e.target.value = "";
              }
            }}
          />
          <span className="dropzone-title">Drop files or click to upload</span>
          <span className="dropzone-hint">.pdf, .txt, .md, .docx (max 10 MB)</span>
        </label>

        <ul className="file-list">
          {files.length === 0 ? (
            <li className="file-item file-empty">No supported files in data/</li>
          ) : (
            files.map((file) => (
              <li key={file.name} className="file-item">
                <span className="file-name" title={file.name}>
                  {file.name}
                </span>
                <span className="file-meta">
                  <span>{formatBytes(file.size_bytes)}</span>
                  {!file.name.includes("/") && (
                    <button
                      type="button"
                      className="btn-delete"
                      title={`Delete ${file.name}`}
                      disabled={busy}
                      onClick={() => onDeleteFile(file.name)}
                    >
                      ×
                    </button>
                  )}
                </span>
              </li>
            ))
          )}
        </ul>

        <div className="ingest-actions">
          <button
            type="button"
            className="btn-primary"
            disabled={busy}
            onClick={() => onIngest(false)}
          >
            Ingest
          </button>
          <button
            type="button"
            className="btn-secondary"
            disabled={busy}
            onClick={() => onIngest(true)}
          >
            Rebuild
          </button>
        </div>

        <button
          type="button"
          className="btn-secondary btn-full"
          disabled={busy}
          onClick={onNewChat}
        >
          New Chat
        </button>

        <div className={notice.kind ? `notice ${notice.kind}` : "notice"} aria-live="polite">
          {notice.text}
        </div>
      </section>
    </aside>
  );
}
