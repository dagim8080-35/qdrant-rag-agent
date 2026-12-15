import type {
  AssistantMode,
  ChatResponse,
  FileItem,
  StatusResponse,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail =
      typeof data?.detail === "string"
        ? data.detail
        : `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data as T;
}

export function fetchStatus(): Promise<StatusResponse> {
  return requestJson<StatusResponse>("/api/status");
}

export async function fetchFiles(): Promise<FileItem[]> {
  const res = await requestJson<{ files: FileItem[] }>("/api/files");
  return res.files ?? [];
}

export function uploadFiles(
  fileList: FileList | File[]
): Promise<{ uploaded: FileItem[] }> {
  const form = new FormData();
  for (const file of Array.from(fileList)) {
    form.append("files", file);
  }
  return requestJson<{ uploaded: FileItem[] }>("/api/upload", {
    method: "POST",
    body: form,
  });
}

export function deleteFile(name: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(
    `/api/files/${encodeURIComponent(name)}`,
    { method: "DELETE" }
  );
}

export function ingestDocuments(rebuild: boolean): Promise<{
  files_loaded: number;
  documents_loaded: number;
  collection_name: string;
  points_count: number;
  rebuilt: boolean;
}> {
  return requestJson("/api/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rebuild }),
  });
}

export function sendChatMessage(
  message: string,
  mode: AssistantMode,
  sessionId: string | null,
  signal?: AbortSignal
): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      message,
      mode,
      session_id: sessionId,
    }),
  });
}

export function resetChatSession(sessionId: string): Promise<{ reset: boolean }> {
  return requestJson<{ reset: boolean }>("/api/chat/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
}
