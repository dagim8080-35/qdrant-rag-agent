"use client";

import * as React from "react";
import {
  FileTextIcon,
  FolderOpenIcon,
  Loader2Icon,
  RefreshCwIcon,
  Trash2Icon,
  UploadCloudIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { FileItem, StatusResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

interface KnowledgeBaseDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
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
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function KnowledgeBaseDialog({
  open,
  onOpenChange,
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
}: KnowledgeBaseDialogProps) {
  const fileInputRef = React.useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = React.useState(false);
  const busy = uploading || ingesting;

  const handleDrop = React.useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setDragging(false);
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0 && !busy) {
        void onUploadFiles(e.dataTransfer.files);
      }
    },
    [onUploadFiles, busy]
  );

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <FolderOpenIcon className="size-4 text-primary" aria-hidden="true" />
            Your Documents
          </DialogTitle>
          <DialogDescription>
            Upload or remove study files (.pdf, .txt, .md, .docx). Changes sync
            automatically for Canova and Quiz Maker.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border bg-card/70 p-3.5 text-xs">
            {statusError ? (
              <span className="text-destructive">{statusError}</span>
            ) : (
              <div className="flex flex-wrap items-center gap-2.5">
                <span
                  aria-hidden="true"
                  className={cn(
                    "size-2 rounded-full",
                    files.length > 0 ? "bg-emerald-500" : "bg-amber-500"
                  )}
                />
                <span className="font-medium">
                  {status === null
                    ? "Checking documents..."
                    : files.length > 0
                      ? `${files.length} file${files.length === 1 ? "" : "s"} synced automatically`
                      : "Upload a file below to get started"}
                </span>
              </div>
            )}
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-7 gap-1.5 px-2 text-xs"
              onClick={onRefreshStatus}
              disabled={statusLoading}
            >
              <RefreshCwIcon
                className={cn("size-3.5", statusLoading && "animate-spin")}
                aria-hidden="true"
              />
              Refresh
            </Button>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.txt,.md,.docx"
              className="hidden"
              aria-label="Upload course files"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  void onUploadFiles(e.target.files);
                  e.target.value = "";
                }
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy}
              className={cn(
                "flex w-full flex-col items-center justify-center rounded-xl border border-dashed px-4 py-5 text-center transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                dragging
                  ? "border-primary bg-primary/10"
                  : "border-border bg-background/40 hover:border-primary/50 hover:bg-accent/40"
              )}
            >
              {busy ? (
                <Loader2Icon
                  className="mb-1.5 size-5 animate-spin text-primary"
                  aria-hidden="true"
                />
              ) : (
                <UploadCloudIcon
                  className="mb-1.5 size-5 text-primary"
                  aria-hidden="true"
                />
              )}
              <span className="text-sm font-medium">
                {uploading
                  ? "Uploading documents..."
                  : ingesting
                    ? "Indexing documents automatically..."
                    : "Drop files here or click to upload"}
              </span>
              <span className="mt-0.5 text-xs text-muted-foreground">
                Supports .pdf, .txt, .md, .docx (max 10 MB per file)
              </span>
            </button>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs font-medium text-muted-foreground">
              <span>Uploaded Files ({files.length})</span>
              <span>Synced automatically</span>
            </div>
            <div className="max-h-52 space-y-1 overflow-y-auto rounded-xl border bg-background/40 p-2">
              {filesLoading && files.length === 0 ? (
                <div className="p-3 text-center text-xs text-muted-foreground">
                  Loading documents...
                </div>
              ) : files.length === 0 ? (
                <div className="p-3 text-center text-xs text-muted-foreground">
                  No documents yet. Upload files above to get started.
                </div>
              ) : (
                files.map((file) => (
                  <div
                    key={file.name}
                    className="group flex items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-xs hover:bg-accent/50"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-2">
                      <FileTextIcon
                        className="size-4 shrink-0 text-muted-foreground"
                        aria-hidden="true"
                      />
                      <span className="truncate font-medium" title={file.name}>
                        {file.name}
                      </span>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <span className="font-mono text-[11px] text-muted-foreground">
                        {formatBytes(file.size_bytes)}
                      </span>
                      <button
                        type="button"
                        onClick={() => void onDeleteFile(file.name)}
                        className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-destructive/15 hover:text-destructive focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                        title={`Delete ${file.name}`}
                        aria-label={`Delete ${file.name}`}
                      >
                        <Trash2Icon className="size-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>

          {actionBanner && (
            <div
              role="status"
              aria-live="polite"
              className={cn(
                "rounded-xl border px-3 py-2 text-xs",
                actionBanner.type === "error"
                  ? "border-destructive/40 bg-destructive/10 text-destructive"
                  : "border-emerald-500/30 bg-emerald-500/10 text-emerald-400"
              )}
            >
              {actionBanner.text}
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
