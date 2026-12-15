"use client";

import * as React from "react";
import {
  BotIcon,
  DatabaseIcon,
  FileTextIcon,
  Loader2Icon,
  RefreshCwIcon,
  RotateCcwIcon,
  SearchIcon,
  Trash2Icon,
  UploadCloudIcon,
} from "lucide-react";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarRail,
} from "@/components/ui/sidebar";
import { Button } from "@/components/ui/button";
import { ThreadList } from "@/components/assistant-ui/thread-list";
import { cn } from "@/lib/utils";
import type { AssistantMode, FileItem, StatusResponse } from "@/lib/types";

interface RagSidebarProps extends React.ComponentProps<typeof Sidebar> {
  mode: AssistantMode;
  onModeChange: (mode: AssistantMode) => void;
  status: StatusResponse | null;
  statusLoading: boolean;
  statusError: string | null;
  onRefreshStatus: () => void;
  files: FileItem[];
  filesLoading: boolean;
  uploading: boolean;
  ingesting: boolean;
  actionBanner: { type: "ok" | "error"; text: string } | null;
  onUploadFiles: (fileList: FileList | File[]) => Promise<void>;
  onDeleteFile: (name: string) => Promise<void>;
  onIngest: (rebuild: boolean) => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function RagSidebar({
  mode,
  onModeChange,
  status,
  statusLoading,
  statusError,
  onRefreshStatus,
  files,
  filesLoading,
  uploading,
  ingesting,
  actionBanner,
  onUploadFiles,
  onDeleteFile,
  onIngest,
  ...props
}: RagSidebarProps) {
  const fileInputRef = React.useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = React.useState(false);

  const handleDrop = React.useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setDragging(false);
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        void onUploadFiles(e.dataTransfer.files);
      }
    },
    [onUploadFiles]
  );

  return (
    <Sidebar {...props}>
      <SidebarHeader className="border-b border-sidebar-border px-3 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <DatabaseIcon className="size-4" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-semibold tracking-tight">
              ASTU Study Companion
            </div>
            <div className="truncate text-xs text-muted-foreground">
              Qdrant Cloud + LlamaIndex
            </div>
          </div>
        </div>
      </SidebarHeader>

      <SidebarContent className="gap-1 px-1 py-2">
        <SidebarGroup className="py-1.5">
          <SidebarGroupLabel className="px-2 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            Assistant Mode
          </SidebarGroupLabel>
          <SidebarGroupContent className="mt-1 px-1">
            <div className="grid grid-cols-2 gap-1 rounded-lg bg-muted/60 p-1">
              <button
                type="button"
                onClick={() => onModeChange("agent")}
                className={cn(
                  "flex items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-xs font-medium transition-colors",
                  mode === "agent"
                    ? "bg-background text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                <BotIcon className="size-3.5" />
                Agent
              </button>
              <button
                type="button"
                onClick={() => onModeChange("rag")}
                className={cn(
                  "flex items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-xs font-medium transition-colors",
                  mode === "rag"
                    ? "bg-background text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                <SearchIcon className="size-3.5" />
                Direct RAG
              </button>
            </div>
            <p className="mt-1.5 px-1 text-[11px] leading-snug text-muted-foreground">
              {mode === "agent"
                ? "FunctionAgent selects Qdrant search, file listing, and index status tools."
                : "Direct vector similarity retrieval + Gemini grounded synthesis."}
            </p>
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup className="py-1.5">
          <div className="flex items-center justify-between px-2">
            <SidebarGroupLabel className="p-0 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
              Qdrant Cloud
            </SidebarGroupLabel>
            <Button
              variant="ghost"
              size="icon"
              className="size-6"
              onClick={onRefreshStatus}
              disabled={statusLoading}
              aria-label="Refresh Qdrant status"
            >
              <RefreshCwIcon
                className={cn("size-3.5", statusLoading && "animate-spin")}
              />
            </Button>
          </div>
          <SidebarGroupContent className="mt-1 px-1">
            <div className="rounded-lg border border-sidebar-border bg-card/60 p-2.5 text-xs">
              {statusError ? (
                <div className="text-destructive">{statusError}</div>
              ) : (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 font-medium">
                      <span
                        className={cn(
                          "size-2 rounded-full",
                          status?.collection_exists
                            ? "bg-emerald-500"
                            : "bg-amber-500"
                        )}
                      />
                      <span className="truncate font-mono">
                        {status?.collection_name ?? "rag_documents"}
                      </span>
                    </span>
                    <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 font-mono text-[11px]">
                      {status ? `${status.points_count} vec` : "..."}
                    </span>
                  </div>
                  {status && (
                    <div className="space-y-0.5 text-[11px] text-muted-foreground">
                      <div className="truncate">LLM: {status.llm_model}</div>
                      <div className="truncate">
                        Embed: {status.embed_model}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup className="py-1.5">
          <div className="flex items-center justify-between px-2">
            <SidebarGroupLabel className="p-0 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
              Documents ({files.length})
            </SidebarGroupLabel>
          </div>
          <SidebarGroupContent className="mt-1 space-y-2 px-1">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              className={cn(
                "flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-3 py-3 text-center transition-colors",
                dragging
                  ? "border-primary bg-accent"
                  : "border-sidebar-border hover:border-foreground/30 hover:bg-accent/50"
              )}
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf,.txt,.md,.docx"
                className="hidden"
                onChange={(e) => {
                  if (e.target.files && e.target.files.length > 0) {
                    void onUploadFiles(e.target.files);
                    e.target.value = "";
                  }
                }}
              />
              {uploading ? (
                <Loader2Icon className="mb-1 size-4 animate-spin text-muted-foreground" />
              ) : (
                <UploadCloudIcon className="mb-1 size-4 text-muted-foreground" />
              )}
              <span className="text-xs font-medium">
                {uploading ? "Uploading..." : "Drop files or click to upload"}
              </span>
              <span className="text-[10px] text-muted-foreground">
                .pdf, .txt, .md, .docx
              </span>
            </div>

            <div className="max-h-40 space-y-1 overflow-y-auto pr-0.5">
              {filesLoading && files.length === 0 ? (
                <div className="px-2 py-1 text-xs text-muted-foreground">
                  Loading files...
                </div>
              ) : files.length === 0 ? (
                <div className="px-2 py-1 text-xs text-muted-foreground">
                  No files in data/ yet.
                </div>
              ) : (
                files.map((file) => (
                  <div
                    key={file.name}
                    className="group flex items-center justify-between gap-2 rounded-md border border-transparent px-2 py-1 text-xs hover:border-sidebar-border hover:bg-accent/50"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-1.5">
                      <FileTextIcon className="size-3.5 shrink-0 text-muted-foreground" />
                      <span className="truncate" title={file.name}>
                        {file.name}
                      </span>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      <span className="text-[10px] text-muted-foreground">
                        {formatBytes(file.size_bytes)}
                      </span>
                      <button
                        type="button"
                        onClick={() => void onDeleteFile(file.name)}
                        className="rounded p-0.5 text-muted-foreground opacity-60 transition hover:bg-destructive/15 hover:text-destructive group-hover:opacity-100"
                        title={`Delete ${file.name}`}
                        aria-label={`Delete ${file.name}`}
                      >
                        <Trash2Icon className="size-3" />
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <Button
                size="sm"
                className="h-8 text-xs"
                disabled={ingesting || files.length === 0}
                onClick={() => void onIngest(false)}
              >
                {ingesting ? (
                  <Loader2Icon className="mr-1.5 size-3.5 animate-spin" />
                ) : null}
                Ingest
              </Button>
              <Button
                size="sm"
                variant="outline"
                className="h-8 text-xs"
                disabled={ingesting || files.length === 0}
                onClick={() => void onIngest(true)}
              >
                <RotateCcwIcon className="mr-1.5 size-3" />
                Rebuild
              </Button>
            </div>

            {actionBanner && (
              <div
                className={cn(
                  "rounded-md border px-2.5 py-1.5 text-[11px] leading-snug",
                  actionBanner.type === "error"
                    ? "border-destructive/40 bg-destructive/10 text-destructive"
                    : "border-emerald-500/30 bg-emerald-500/10 text-emerald-400"
                )}
              >
                {actionBanner.text}
              </div>
            )}
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup className="py-1.5">
          <SidebarGroupLabel className="px-2 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            Threads
          </SidebarGroupLabel>
          <SidebarGroupContent className="mt-1 px-1">
            <ThreadList />
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter className="border-t border-sidebar-border px-3 py-2">
        <div className="text-[11px] text-muted-foreground">
          Powered by <span className="font-medium text-foreground">assistant-ui</span>
        </div>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  );
}
