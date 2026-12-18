"use client";

import * as React from "react";
import {
  AssistantRuntimeProvider,
  useLocalRuntime,
  useRemoteThreadListRuntime,
  type ChatModelAdapter,
} from "@assistant-ui/react";
import { createCanovaThreadListAdapter } from "@/lib/thread-list-adapter";
import {
  GraduationCapIcon,
  MessageSquareIcon,
  MoonIcon,
  RotateCcwIcon,
  SunIcon,
} from "lucide-react";
import { KnowledgeBaseDialog } from "@/components/knowledge-base-dialog";
import { QuizPanel } from "@/components/quiz-panel";
import { Thread } from "@/components/assistant-ui/thread";
import { RagSidebar } from "@/components/rag-sidebar";
import { cn } from "@/lib/utils";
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
  clearAllThreads,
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
  FileItem,
  StatusResponse,
} from "@/lib/types";

function waitMs(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve();
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve();
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export const Assistant = () => {
  const [activeView, setActiveView] = React.useState<"chat" | "quiz">("chat");
  const [kbOpen, setKbOpen] = React.useState(false);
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
  const [clearingHistory, setClearingHistory] = React.useState(false);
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
        err instanceof Error ? err.message : "Failed to connect to Canova"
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
      async *run({ messages, abortSignal, unstable_threadId }) {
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

        const firstMessageKey = messages[0]?.id;
        const threadKey = unstable_threadId || firstMessageKey || "default";
        const currentSessionId =
          messages.length <= 1
            ? null
            : sessionMapRef.current.get(threadKey) ?? null;

        yield {
          content: [],
          status: { type: "running" },
        };

        const data = await sendChatMessage(
          prompt,
          modeRef.current,
          currentSessionId,
          abortSignal,
          unstable_threadId || null
        );

        if (data.session_id) {
          sessionMapRef.current.set(threadKey, data.session_id);
        }

        if (data.tool_calls && data.tool_calls.length > 0) {
          void loadStatus();
          void loadFiles();
        }

        const fullText = (data.answer || "").trim() || "(No response returned)";
        const reducedMotion =
          typeof window !== "undefined" &&
          window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

        if (!reducedMotion && fullText.length > 12) {
          const tokens = fullText.match(/\S+\s*/g) ?? [fullText];
          const step = Math.max(1, Math.ceil(tokens.length / 42));
          for (let i = step; i < tokens.length; i += step) {
            if (abortSignal.aborted) {
              yield {
                content: [{ type: "text", text: tokens.slice(0, i).join("") }],
                status: { type: "incomplete", reason: "cancelled" },
              };
              return;
            }
            yield {
              content: [{ type: "text", text: tokens.slice(0, i).join("") }],
              status: { type: "running" },
            };
            await waitMs(18, abortSignal);
          }
        }

        yield {
          content: [{ type: "text", text: fullText }],
          status: { type: "complete", reason: "stop" },
        };
      },
    }),
    [loadStatus, loadFiles]
  );

  const threadListAdapter = React.useMemo(
    () => createCanovaThreadListAdapter(),
    []
  );

  const runtime = useRemoteThreadListRuntime({
    runtimeHook: function CanovaThreadRuntimeHook() {
      return useLocalRuntime(chatModelAdapter);
    },
    adapter: threadListAdapter,
  });

  const handleDeleteFile = React.useCallback(
    async (name: string) => {
      setActionBanner(null);
      try {
        await deleteFile(name);
        setActionBanner({
          type: "ok",
          text: `Removed '${name}' from your files and search index.`,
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

  const handleUploadAndIngest = React.useCallback(
    async (fileList: FileList | File[]) => {
      setUploading(true);
      setActionBanner(null);
      try {
        const uploaded = await uploadFiles(fileList);
        const count = uploaded.uploaded?.length ?? 0;
        setUploading(false);
        setIngesting(true);
        const res = await ingestDocuments(false);
        const syncedCount = res.new_files + res.updated_files;
        setActionBanner({
          type: "ok",
          text:
            syncedCount > 0
              ? `Added ${count} file(s) and updated your document index.`
              : `Uploaded ${count} file(s) — already up to date in index.`,
        });
        await Promise.all([loadFiles(), loadStatus()]);
      } catch (err) {
        setActionBanner({
          type: "error",
          text:
            err instanceof Error
              ? err.message
              : "Upload and indexing failed",
        });
      } finally {
        setUploading(false);
        setIngesting(false);
      }
    },
    [loadFiles, loadStatus]
  );

  const handleNewChat = React.useCallback(async () => {
    const activeThreadId =
      runtime.threads.getState().mainThreadId || "default";
    const firstMsgId = runtime.thread.getState().messages[0]?.id;
    const sessionKey =
      sessionMapRef.current.get(activeThreadId) ??
      (firstMsgId ? sessionMapRef.current.get(firstMsgId) : undefined);

    if (sessionKey) {
      sessionMapRef.current.delete(activeThreadId);
      if (firstMsgId) sessionMapRef.current.delete(firstMsgId);
      try {
        await resetChatSession(sessionKey);
      } catch {
        // Ignore reset failure if backend session already expired
      }
    }

    setActiveView("chat");
    try {
      runtime.thread.cancelRun();
    } catch {
      // Ignore when no active run
    }
    const { newThreadId, mainThreadId } = runtime.threads.getState();
    if (newThreadId && newThreadId === mainThreadId) {
      runtime.thread.reset([]);
    } else {
      await runtime.threads.switchToNewThread();
    }
  }, [runtime]);

  const handleClearChatHistory = React.useCallback(async () => {
    setClearingHistory(true);
    setActionBanner(null);
    try {
      const state = runtime.threads.getState();
      const loadedIds = [
        ...state.threadIds,
        ...state.archivedThreadIds,
      ];
      const res = await clearAllThreads();
      sessionMapRef.current.clear();

      for (const tid of loadedIds) {
        try {
          await runtime.threads.getItemById(tid).delete();
        } catch {
          // Ignore individual runtime cleanup errors
        }
      }

      try {
        runtime.thread.cancelRun();
      } catch {
        // Ignore when no active run
      }

      const after = runtime.threads.getState();
      if (after.newThreadId && after.newThreadId === after.mainThreadId) {
        runtime.thread.reset([]);
      } else {
        await runtime.threads.switchToNewThread();
      }

      setActionBanner({
        type: "ok",
        text:
          res.cleared > 0
            ? `Deleted ${res.cleared} conversation(s) from chat history.`
            : "Chat history is already empty.",
      });
    } catch (err) {
      setActionBanner({
        type: "error",
        text:
          err instanceof Error ? err.message : "Failed to clear chat history",
      });
    } finally {
      setClearingHistory(false);
    }
  }, [runtime]);

  const handleAskTutorFromQuiz = React.useCallback(
    (prompt: string) => {
      setActiveView("chat");
      runtime.thread.append(prompt);
    },
    [runtime]
  );

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <a
        href="#main-workspace"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-xs focus:font-medium focus:text-primary-foreground focus:shadow-lg"
      >
        Skip to workspace
      </a>
      <SidebarProvider>
        <div className="flex h-dvh w-full pr-0.5">
          <RagSidebar
            onClearHistory={handleClearChatHistory}
            clearingHistory={clearingHistory}
          />
          <SidebarInset>
            <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between gap-2 border-b bg-background/85 px-4 backdrop-blur-md">
              <div className="flex items-center gap-2">
                <SidebarTrigger />
                <Separator orientation="vertical" className="mr-2 h-4" />
                <Breadcrumb>
                  <BreadcrumbList>
                    <BreadcrumbItem className="hidden md:block">
                      <span className="text-muted-foreground">
                        Canova
                      </span>
                    </BreadcrumbItem>
                    <BreadcrumbSeparator className="hidden md:block" />
                    <BreadcrumbItem>
                      <BreadcrumbPage>
                        {activeView === "quiz"
                          ? "Quiz & Stats"
                          : mode === "agent"
                            ? "Assistant"
                            : "Notes Only"}
                      </BreadcrumbPage>
                    </BreadcrumbItem>
                  </BreadcrumbList>
                </Breadcrumb>
              </div>
              <div className="flex items-center gap-2">
                <div
                  role="tablist"
                  aria-label="Workspace view"
                  className="flex items-center rounded-lg border bg-muted/60 p-0.5 text-xs"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeView === "chat"}
                    onClick={() => setActiveView("chat")}
                    className={cn(
                      "flex items-center gap-1.5 rounded-md px-2.5 py-1.5 font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      activeView === "chat"
                        ? "bg-primary text-primary-foreground shadow-xs"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <MessageSquareIcon className="size-3.5" aria-hidden="true" />
                    <span>Chat</span>
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeView === "quiz"}
                    onClick={() => setActiveView("quiz")}
                    className={cn(
                      "flex items-center gap-1.5 rounded-md px-2.5 py-1.5 font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      activeView === "quiz"
                        ? "bg-primary text-primary-foreground shadow-xs"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <GraduationCapIcon className="size-3.5" aria-hidden="true" />
                    <span>Quiz & Stats</span>
                  </button>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-8"
                  onClick={() => void handleNewChat()}
                  title="New conversation"
                  aria-label="New conversation"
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
            <main id="main-workspace" className="flex flex-1 flex-col overflow-hidden">
              <div
                className={
                  activeView === "chat"
                    ? "flex-1 overflow-hidden"
                    : "hidden"
                }
              >
                <Thread
                  mode={mode}
                  onModeChange={setMode}
                  filesCount={files.length}
                  uploading={uploading}
                  ingesting={ingesting}
                  actionBanner={actionBanner}
                  onUploadAndIngest={handleUploadAndIngest}
                  onOpenKnowledgeBase={() => setKbOpen(true)}
                />
              </div>
              <div
                className={
                  activeView === "quiz"
                    ? "flex-1 overflow-hidden"
                    : "hidden"
                }
              >
                <QuizPanel
                  files={files}
                  status={status}
                  onAskTutor={handleAskTutorFromQuiz}
                />
              </div>
            </main>
          </SidebarInset>
        </div>
      </SidebarProvider>
      <KnowledgeBaseDialog
        open={kbOpen}
        onOpenChange={setKbOpen}
        status={status}
        statusLoading={statusLoading}
        statusError={statusError}
        onRefreshStatus={refreshAll}
        files={files}
        filesLoading={filesLoading}
        uploading={uploading}
        ingesting={ingesting}
        actionBanner={actionBanner}
        onUploadFiles={handleUploadAndIngest}
        onDeleteFile={handleDeleteFile}
      />
    </AssistantRuntimeProvider>
  );
};
