"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ChatPane } from "@/components/ChatPane";
import { Sidebar } from "@/components/Sidebar";
import {
  deleteFile,
  fetchFiles,
  fetchStatus,
  ingestDocuments,
  resetChatSession,
  sendChatMessage,
  uploadFiles,
} from "@/lib/api";
import type {
  AssistantMode,
  ChatMessage,
  FileItem,
  StatusResponse,
} from "@/lib/types";

export default function HomePage() {
  const [mode, setMode] = useState<AssistantMode>("agent");
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [files, setFiles] = useState<FileItem[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ text: string; kind: "ok" | "err" | "" }>({
    text: "",
    kind: "",
  });

  const refreshAll = useCallback(async () => {
    const [statusRes, filesRes] = await Promise.allSettled([
      fetchStatus(),
      fetchFiles(),
    ]);
    if (statusRes.status === "fulfilled") {
      setStatus(statusRes.value);
      setStatusError(null);
    } else {
      setStatusError(
        statusRes.reason instanceof Error
          ? statusRes.reason.message
          : "Failed to reach backend API"
      );
    }
    if (filesRes.status === "fulfilled") {
      setFiles(filesRes.value);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  async function handleUpload(fileList: FileList) {
    setBusy(true);
    setNotice({ text: "Uploading files…", kind: "" });
    try {
      const res = await uploadFiles(fileList);
      setNotice({
        text: `Uploaded ${res.uploaded.length} file(s). Click Ingest to index.`,
        kind: "ok",
      });
      await refreshAll();
    } catch (err) {
      setNotice({
        text: err instanceof Error ? err.message : "Upload failed",
        kind: "err",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteFile(name: string) {
    setBusy(true);
    setNotice({ text: `Deleting ${name}…`, kind: "" });
    try {
      await deleteFile(name);
      setNotice({
        text: `Deleted ${name}. Click Rebuild to remove old vectors.`,
        kind: "ok",
      });
      await refreshAll();
    } catch (err) {
      setNotice({
        text: err instanceof Error ? err.message : "Delete failed",
        kind: "err",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleIngest(rebuild: boolean) {
    setBusy(true);
    setNotice({
      text: rebuild
        ? "Rebuilding Qdrant collection…"
        : "Ingesting documents into Qdrant…",
      kind: "",
    });
    try {
      const res = await ingestDocuments(rebuild);
      setSessionId(null);
      setNotice({
        text: `Indexed ${res.files_loaded} file(s) (${res.points_count} vectors in Qdrant).`,
        kind: "ok",
      });
      await refreshAll();
    } catch (err) {
      setNotice({
        text: err instanceof Error ? err.message : "Ingest failed",
        kind: "err",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleNewChat() {
    if (sessionId) {
      await resetChatSession(sessionId).catch(() => {});
    }
    setSessionId(null);
    setMessages([]);
  }

  async function handleSend(text: string) {
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text,
    };
    const pendingId = `a-pending-${Date.now()}`;
    const pendingMsg: ChatMessage = {
      id: pendingId,
      role: "assistant",
      content:
        mode === "agent"
          ? "Agent thinking & running tools…"
          : "Searching Qdrant & generating answer…",
      pending: true,
    };

    setMessages((prev) => [...prev, userMsg, pendingMsg]);
    setBusy(true);

    try {
      const res = await sendChatMessage(text, mode, sessionId);
      setSessionId(res.session_id);
      const replyMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: res.answer,
        tool_calls: res.tool_calls,
        sources: res.sources,
      };
      setMessages((prev) =>
        prev.map((m) => (m.id === pendingId ? replyMsg : m))
      );

      if (
        res.tool_calls?.some((tc) => tc.tool_name === "ingest_documents")
      ) {
        await refreshAll();
      }
    } catch (err) {
      const errMsg: ChatMessage = {
        id: `a-err-${Date.now()}`,
        role: "assistant",
        content: err instanceof Error ? err.message : "Request failed",
        error: true,
      };
      setMessages((prev) =>
        prev.map((m) => (m.id === pendingId ? errMsg : m))
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        mode={mode}
        onModeChange={setMode}
        status={status}
        statusError={statusError}
        files={files}
        busy={busy}
        notice={notice}
        onRefresh={() => void refreshAll()}
        onUpload={(list) => void handleUpload(list)}
        onDeleteFile={(name) => void handleDeleteFile(name)}
        onIngest={(rebuild) => void handleIngest(rebuild)}
        onNewChat={() => void handleNewChat()}
      />
      <ChatPane
        mode={mode}
        messages={messages}
        busy={busy}
        onSend={(text) => void handleSend(text)}
        onNewChat={() => void handleNewChat()}
      />
    </div>
  );
}
