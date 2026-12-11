"use client";

import React, { useEffect, useRef, useState } from "react";
import type { AssistantMode, ChatMessage } from "@/lib/types";

interface ChatPaneProps {
  mode: AssistantMode;
  messages: ChatMessage[];
  busy: boolean;
  onSend: (text: string) => void;
  onNewChat: () => void;
}

const STARTERS: Record<AssistantMode, string[]> = {
  agent: [
    "Check Qdrant status and list my documents.",
    "How does external storage work?",
    "Read sample_notes.md and summarize supported file types.",
  ],
  rag: [
    "How does external storage work?",
    "What file types are supported?",
    "Summarize the key points in the documents.",
  ],
};

export function ChatPane({
  mode,
  messages,
  busy,
  onSend,
  onNewChat,
}: ChatPaneProps) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function submitDraft() {
    const clean = draft.trim();
    if (!clean || busy) return;
    setDraft("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    onSend(clean);
  }

  return (
    <main className="chat-pane">
      <header className="chat-header">
        <div>
          <h2>
            {mode === "agent" ? "Knowledge Base Agent" : "Knowledge Base Chat"}
          </h2>
          <p className="subtitle">
            {mode === "agent"
              ? "Analyzes requests, chooses tools (Qdrant RAG search, local files, ingestion), and maintains context."
              : "Answers grounded in chunks retrieved directly from Qdrant Cloud."}
          </p>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={onNewChat}
          disabled={busy}
        >
          New Chat
        </button>
      </header>

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="empty-state">
            <h3>
              {mode === "agent"
                ? "Ask a question or give the agent a task"
                : "Ask anything about your indexed documents"}
            </h3>
            <p>
              Upload documents on the left, click <strong>Ingest</strong>, or try a
              starter prompt below:
            </p>
            <div className="prompt-chips">
              {STARTERS[mode].map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="chip"
                  disabled={busy}
                  onClick={() => onSend(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`message ${msg.role}${msg.error ? " error" : ""}`}
            >
              <div>{msg.content}</div>

              {msg.tool_calls && msg.tool_calls.length > 0 && (
                <details className="traces-details">
                  <summary>Tool Calls ({msg.tool_calls.length})</summary>
                  <div className="traces-list">
                    {msg.tool_calls.map((tc, idx) => (
                      <div key={`${msg.id}-tc-${idx}`} className="trace-card">
                        <div className="trace-header">
                          <code>
                            {idx + 1}. {tc.tool_name}(
                            {JSON.stringify(tc.tool_kwargs)})
                          </code>
                        </div>
                        <div className="trace-output">
                          {tc.output.length > 320
                            ? `${tc.output.slice(0, 320)}…`
                            : tc.output}
                        </div>
                      </div>
                    ))}
                  </div>
                </details>
              )}

              {msg.sources && msg.sources.length > 0 && (
                <details className="sources-details">
                  <summary>Sources ({msg.sources.length})</summary>
                  <div className="sources-list">
                    {msg.sources.map((src, idx) => (
                      <div key={`${msg.id}-src-${idx}`} className="source-card">
                        <div className="source-header">
                          <span>{src.file_name}</span>
                          <span className="source-score">
                            {typeof src.score === "number"
                              ? `score ${src.score.toFixed(4)}`
                              : "score n/a"}
                          </span>
                        </div>
                        <div className="source-snippet">
                          {src.text.length > 280
                            ? `${src.text.slice(0, 280)}…`
                            : src.text}
                        </div>
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          submitDraft();
        }}
      >
        <textarea
          ref={textareaRef}
          rows={1}
          value={draft}
          maxLength={4000}
          placeholder={
            mode === "agent"
              ? "Ask a question or give the agent a task… (Enter to send)"
              : "Ask a question… (Enter to send, Shift+Enter for newline)"
          }
          onChange={(e) => {
            setDraft(e.target.value);
            e.target.style.height = "auto";
            e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submitDraft();
            }
          }}
        />
        <button
          type="submit"
          className="btn-primary"
          disabled={busy || !draft.trim()}
        >
          Send
        </button>
      </form>
    </main>
  );
}
