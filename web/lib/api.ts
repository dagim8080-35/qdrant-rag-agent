import type {
  AggregateQuizStats,
  AssistantMode,
  ChatResponse,
  FileItem,
  GeneratedQuiz,
  QuizDifficulty,
  QuizSubmitResponse,
  StatusResponse,
  ThreadRecord,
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
  new_files: number;
  updated_files: number;
  skipped_files: number;
  removed_files: number;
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
  signal?: AbortSignal,
  threadId?: string | null
): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      message,
      mode,
      session_id: sessionId,
      thread_id: threadId ?? null,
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

export function generateQuiz(params: {
  topic: string;
  num_questions: number;
  difficulty: QuizDifficulty;
  source_file: string | null;
}): Promise<GeneratedQuiz> {
  return requestJson<GeneratedQuiz>("/api/quiz/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export function submitQuiz(params: {
  quiz_id: string;
  answers: Record<string, number>;
  duration_seconds: number;
}): Promise<QuizSubmitResponse> {
  return requestJson<QuizSubmitResponse>("/api/quiz/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export function fetchQuizStats(): Promise<AggregateQuizStats> {
  return requestJson<AggregateQuizStats>("/api/quiz/stats");
}

export function clearQuizStats(): Promise<AggregateQuizStats> {
  return requestJson<AggregateQuizStats>("/api/quiz/stats", {
    method: "DELETE",
  });
}

export async function fetchThreads(): Promise<ThreadRecord[]> {
  const res = await requestJson<{ threads: ThreadRecord[] }>("/api/threads");
  return res.threads ?? [];
}

export function createThread(
  threadId: string,
  title = "New Conversation"
): Promise<ThreadRecord> {
  return requestJson<ThreadRecord>("/api/threads", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ thread_id: threadId, title }),
  });
}

export function fetchThread(threadId: string): Promise<ThreadRecord> {
  return requestJson<ThreadRecord>(
    `/api/threads/${encodeURIComponent(threadId)}`
  );
}

export function updateThread(
  threadId: string,
  patch: { title?: string; status?: "regular" | "archived"; mode?: AssistantMode }
): Promise<ThreadRecord> {
  return requestJson<ThreadRecord>(
    `/api/threads/${encodeURIComponent(threadId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }
  );
}

export function deleteThread(threadId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(
    `/api/threads/${encodeURIComponent(threadId)}`,
    { method: "DELETE" }
  );
}

export function clearAllThreads(): Promise<{ cleared: number }> {
  return requestJson<{ cleared: number }>("/api/threads", {
    method: "DELETE",
  });
}

export function fetchThreadMessages(threadId: string): Promise<{
  headId?: string | null;
  messages: unknown[];
}> {
  return requestJson<{ headId?: string | null; messages: unknown[] }>(
    `/api/threads/${encodeURIComponent(threadId)}/messages`
  );
}

export function appendThreadMessage(
  threadId: string,
  item: { parentId: string | null; message: unknown }
): Promise<{ saved: boolean; thread_id: string }> {
  return requestJson<{ saved: boolean; thread_id: string }>(
    `/api/threads/${encodeURIComponent(threadId)}/messages`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(item),
    }
  );
}
