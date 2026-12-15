"use client";

import * as React from "react";
import {
  AssistantRuntimeProvider,
  useLocalRuntime,
  type ChatModelAdapter,
  type ThreadAssistantMessagePart,
  type ToolCallMessagePart,
} from "@assistant-ui/react";
import type { ReadonlyJSONObject } from "assistant-stream/utils";
import { MoonIcon, RotateCcwIcon, SunIcon } from "lucide-react";
import { Thread } from "@/components/assistant-ui/thread";
import { RagSidebar } from "@/components/rag-sidebar";
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from "@/components/ui/breadcrumb";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar";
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
  ChatResponse,
  FileItem,
  SourceSnippet,
  StatusResponse,
} from "@/lib/types";

function formatSourcesMarkdown(sources: SourceSnippet[]): string {
  if (!sources || sources.length === 0) return "";
  const lines = sources.map((src, index) => {
    const scoreText =
      src.score !== null && src.score !== undefined
        ? ` (score: ${src.score.toFixed(3)})`
        : "";
    const excerpt = src.text.replace(/\s+/g, " ").trim().slice(0, 220);
    const ellipsis = src.text.length > 220 ? "..." : "";
    return `${index + 1}. **\`${src.file_name}\`**${scoreText}\n   > ${excerpt}${ellipsis}`;
  });
  return `\n\n---\n**Sources**\n${lines.join("\n")}`;
}

function toJsonObject(obj: Record<string, unknown> | undefined): ReadonlyJSONObject {
  try {
    return JSON.parse(JSON.stringify(obj ?? {})) as ReadonlyJSONObject;
  } catch {
    return {};
  }
}

function buildAssistantParts(res: ChatResponse): ThreadAssistantMessagePart[] {
  const parts: ThreadAssistantMessagePart[] = [];

  res.tool_calls?.forEach((tc, idx) => {
    const argsObj = toJsonObject(tc.tool_kwargs);
    const toolPart: ToolCallMessagePart = {
      type: "tool-call",
      toolCallId: `tool-${Date.now()}-${idx}`,
      toolName: tc.tool_name,
      args: argsObj,
      argsText: JSON.stringify(argsObj, null, 2),
      result: tc.output,
    };
    parts.push(toolPart);
  });

  const body = (res.answer || "").trim() || "(No response returned)";
  const markdown = `${body}${formatSourcesMarkdown(res.sources ?? [])}`;
  parts.push({ type: "text", text: markdown });
  return parts;
}

export const Assistant = () => {
  const [mode, setMode] = React.useState<AssistantMode>("agent");
  const modeRef = React.useRef<AssistantMode>(mode);
  React.useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  const [isDark, setIsDark] = React.useState(true);
  const toggleTheme = React.useCallback(() => {
    setIsDark((prev) => {
      const next = !prev;
      if (typeof document !== "undefined") {
        document.documentElement.classList.toggle("dark", next);
      }
      return next;
    });
  }, []);

  const sessionMapRef = React.useRef<Map<string, string>>(new Map());

  const [status, setStatus] = React.useState<StatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = React.useState(false);
  const [statusError, setStatusError] = React.useState<string | null>(null);

  const [files, setFiles] = React.useState<FileItem[]>([]);
  const [filesLoading, setFilesLoading] = React.useState(false);
  const [uploading, setUploading] = React.useState(false);
  const [ingesting, setIngesting] = React.useState(false);
  const [actionBanner, setActionBanner] = React.useState<{
    type: "ok" | "error";
    text: string;
  } | null>(null);

  const loadStatus = React.useCallback(async () => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const data = await fetchStatus();
      setStatus(data);
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : "Failed to reach Qdrant backend"
      );
    } finally {
      setStatusLoading(false);
    }
  }, []);

  const loadFiles = React.useCallback(async () => {
    setFilesLoading(true);
    try {
      const data = await fetchFiles();
      setFiles(data);
    } catch (err) {
      setActionBanner({
        type: "error",
        text: err instanceof Error ? err.message : "Failed to load files",
      });
    } finally {
      setFilesLoading(false);
    }
  }, []);

  const refreshAll = React.useCallback(() => {
    void loadStatus();
    void loadFiles();
  }, [loadStatus, loadFiles]);

  React.useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const chatModelAdapter = React.useMemo<ChatModelAdapter>(
    () => ({
      run: async ({ messages, abortSignal, unstable_threadId }) => {
        const lastUser = [...messages]
          .reverse()
          .find((msg) => msg.role === "user");
        const prompt =
          lastUser?.content
            .filter((part) => part.type === "text")
            .map((part) => part.text)
            .join("\n")
            .trim() ?? "";

        if (!prompt) {
          throw new Error("Please enter a question.");
        }

        const threadKey = unstable_threadId || "default";
        const currentSessionId = sessionMapRef.current.get(threadKey) ?? null;

        const data = await sendChatMessage(
          prompt,
          modeRef.current,
          currentSessionId,
          abortSignal
        );

        if (data.session_id) {
          sessionMapRef.current.set(threadKey, data.session_id);
        }

        if (data.tool_calls && data.tool_calls.length > 0) {
          void loadStatus();
          void loadFiles();
        }

        return {
          content: buildAssistantParts(data),
          status: { type: "complete", reason: "stop" },
        };
      },
    }),
    [loadStatus, loadFiles]
  );

  const runtime = useLocalRuntime(chatModelAdapter);

  const handleUploadFiles = React.useCallback(
    async (fileList: FileList | File[]) => {
      setUploading(true);
      setActionBanner(null);
      try {
        const res = await uploadFiles(fileList);
        const count = res.uploaded?.length ?? 0;
        setActionBanner({
          type: "ok",
          text: `Uploaded ${count} file(s). Click Ingest to index into Qdrant Cloud.`,
        });
        await loadFiles();
        await loadStatus();
      } catch (err) {
        setActionBanner({
          type: "error",
          text: err instanceof Error ? err.message : "Upload failed",
        });
      } finally {
        setUploading(false);
      }
    },
    [loadFiles, loadStatus]
  );

  const handleDeleteFile = React.useCallback(
    async (name: string) => {
      setActionBanner(null);
      try {
        await deleteFile(name);
        setActionBanner({
          type: "ok",
          text: `Deleted '${name}' from data/. Rebuild to prune old vectors.`,
        });
        await loadFiles();
        await loadStatus();
      } catch (err) {
        setActionBanner({
          type: "error",
          text: err instanceof Error ? err.message : "Delete failed",
        });
      }
    },
    [loadFiles, loadStatus]
  );

  const handleIngest = React.useCallback(
    async (rebuild: boolean) => {
      setIngesting(true);
      setActionBanner(null);
      try {
        const res = await ingestDocuments(rebuild);
        setActionBanner({
          type: "ok",
          text: `${res.rebuilt ? "Rebuilt" : "Ingested"} ${res.files_loaded} file(s) -> ${res.points_count} vectors in '${res.collection_name}'.`,
        });
        await loadStatus();
      } catch (err) {
        setActionBanner({
          type: "error",
          text: err instanceof Error ? err.message : "Ingestion failed",
        });
      } finally {
        setIngesting(false);
      }
    },
    [loadStatus]
  );

  const handleNewChat = React.useCallback(async () => {
    const activeThreadId =
      runtime.threads.getState().mainThreadId || "default";
    const existingSession = sessionMapRef.current.get(activeThreadId);
    if (existingSession) {
      sessionMapRef.current.delete(activeThreadId);
      try {
        await resetChatSession(existingSession);
      } catch {
        // Ignore reset failure if backend session already expired
      }
    }
    await runtime.threads.switchToNewThread();
  }, [runtime]);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <SidebarProvider>
        <div className="flex h-dvh w-full pr-0.5">
          <RagSidebar
            mode={mode}
            onModeChange={setMode}
            status={status}
            statusLoading={statusLoading}
            statusError={statusError}
            onRefreshStatus={refreshAll}
            files={files}
            filesLoading={filesLoading}
            uploading={uploading}
            ingesting={ingesting}
            actionBanner={actionBanner}
            onUploadFiles={handleUploadFiles}
            onDeleteFile={handleDeleteFile}
            onIngest={handleIngest}
          />
          <SidebarInset>
            <header className="flex h-14 shrink-0 items-center justify-between gap-2 border-b px-4">
              <div className="flex items-center gap-2">
                <SidebarTrigger />
                <Separator orientation="vertical" className="mr-2 h-4" />
                <Breadcrumb>
                  <BreadcrumbList>
                    <BreadcrumbItem className="hidden md:block">
                      <span className="text-muted-foreground">
                        ASTU Study Companion
                      </span>
                    </BreadcrumbItem>
                    <BreadcrumbSeparator className="hidden md:block" />
                    <BreadcrumbItem>
                      <BreadcrumbPage>
                        {mode === "agent"
                          ? "Integrating Agent (Tools + RAG)"
                          : "Direct Qdrant RAG"}
                      </BreadcrumbPage>
                    </BreadcrumbItem>
                  </BreadcrumbList>
                </Breadcrumb>
              </div>
              <div className="flex items-center gap-2">
                {status && (
                  <span className="hidden items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] text-muted-foreground sm:inline-flex">
                    <span
                      className={`size-1.5 rounded-full ${
                        status.collection_exists
                          ? "bg-emerald-500"
                          : "bg-amber-500"
                      }`}
                    />
                    {status.collection_name} · {status.points_count} vec
                  </span>
                )}
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-8"
                  onClick={() => void handleNewChat()}
                  title="New chat session"
                  aria-label="New chat session"
                >
                  <RotateCcwIcon className="size-4" />
                </Button>
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-8"
                  onClick={toggleTheme}
                  title={isDark ? "Switch to light mode" : "Switch to dark mode"}
                  aria-label="Toggle theme"
                >
                  {isDark ? (
                    <SunIcon className="size-4" />
                  ) : (
                    <MoonIcon className="size-4" />
                  )}
                </Button>
              </div>
            </header>
            <div className="flex-1 overflow-hidden">
              <Thread mode={mode} />
            </div>
          </SidebarInset>
        </div>
      </SidebarProvider>
    </AssistantRuntimeProvider>
  );
};
