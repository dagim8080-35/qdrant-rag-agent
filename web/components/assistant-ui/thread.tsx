import {
  ComposerAttachments,
  UserMessageAttachments,
} from "@/components/assistant-ui/attachment";
import { MarkdownText } from "@/components/assistant-ui/markdown-text";
import { Reasoning, ReasoningGroup } from "@/components/assistant-ui/reasoning";
import { ToolFallback } from "@/components/assistant-ui/tool-fallback";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { Button } from "@/components/ui/button";
import type { AssistantMode } from "@/lib/types";
import { cn } from "@/lib/utils";
import {
  ActionBarMorePrimitive,
  ActionBarPrimitive,
  AuiIf,
  BranchPickerPrimitive,
  ComposerPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAui,
} from "@assistant-ui/react";
import {
  ArrowDownIcon,
  ArrowUpIcon,
  BotIcon,
  CheckIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CopyIcon,
  DownloadIcon,
  FolderOpenIcon,
  Loader2Icon,
  MoreHorizontalIcon,
  PencilIcon,
  PlusIcon,
  RefreshCwIcon,
  SearchIcon,
  SparklesIcon,
  SquareIcon,
  UploadCloudIcon,
} from "lucide-react";
import * as React from "react";
import type { FC } from "react";

const STARTER_SUGGESTIONS = [
  {
    title: "Summarize my notes",
    label: "Get a clear overview of your uploaded files",
    prompt: "Summarize the main topics covered in my uploaded documents with citations.",
  },
  {
    title: "List my documents",
    label: "See which study files are ready",
    prompt: "List all uploaded documents currently available to study.",
  },
  {
    title: "Explain key concepts",
    label: "Break down definitions step by step",
    prompt: "Explain the core concepts from my notes with clear examples.",
  },
  {
    title: "Find exact citations",
    label: "Check source files and page numbers",
    prompt: "What are the key takeaways from my notes, and which files and pages support them?",
  },
];

export interface ThreadProps {
  mode?: AssistantMode;
  onModeChange?: (mode: AssistantMode) => void;
  filesCount?: number;
  uploading?: boolean;
  ingesting?: boolean;
  actionBanner?: { type: "ok" | "error"; text: string } | null;
  onUploadAndIngest?: (files: FileList | File[]) => Promise<void>;
  onOpenKnowledgeBase?: () => void;
}

export const Thread: FC<ThreadProps> = ({
  mode = "agent",
  onModeChange,
  filesCount = 0,
  uploading = false,
  ingesting = false,
  actionBanner = null,
  onUploadAndIngest,
  onOpenKnowledgeBase,
}) => {
  return (
    <ThreadPrimitive.Root
      className="aui-root aui-thread-root @container flex h-full flex-col bg-background"
      style={{
        ["--thread-max-width" as string]: "44rem",
      }}
    >
      <ThreadPrimitive.Viewport
        turnAnchor="top"
        className="aui-thread-viewport relative flex flex-1 flex-col overflow-x-auto overflow-y-scroll scroll-smooth px-4 pt-4"
      >
        <AuiIf condition={(s) => s.thread.isEmpty}>
          <ThreadWelcome />
        </AuiIf>

        <ThreadPrimitive.Messages
          components={{
            UserMessage,
            EditComposer,
            AssistantMessage,
          }}
        />

        <ThreadPrimitive.ViewportFooter className="aui-thread-viewport-footer sticky bottom-0 mx-auto mt-auto flex w-full max-w-(--thread-max-width) flex-col gap-3 overflow-visible rounded-t-3xl bg-background pb-4 md:pb-6">
          <ThreadScrollToBottom />
          <Composer
            mode={mode}
            onModeChange={onModeChange}
            filesCount={filesCount}
            uploading={uploading}
            ingesting={ingesting}
            actionBanner={actionBanner}
            onUploadAndIngest={onUploadAndIngest}
            onOpenKnowledgeBase={onOpenKnowledgeBase}
          />
        </ThreadPrimitive.ViewportFooter>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
};

const ThreadScrollToBottom: FC = () => {
  return (
    <ThreadPrimitive.ScrollToBottom asChild>
      <TooltipIconButton
        tooltip="Scroll to bottom"
        variant="outline"
        className="aui-thread-scroll-to-bottom absolute -top-12 z-10 self-center rounded-full p-4 disabled:invisible dark:bg-background dark:hover:bg-accent"
      >
        <ArrowDownIcon />
      </TooltipIconButton>
    </ThreadPrimitive.ScrollToBottom>
  );
};

const ThreadWelcome: FC = () => {
  return (
    <div className="aui-thread-welcome-root mx-auto my-auto flex w-full max-w-(--thread-max-width) grow flex-col">
      <div className="aui-thread-welcome-center flex w-full grow flex-col items-center justify-center">
        <div className="aui-thread-welcome-message flex size-full flex-col justify-center px-4">
          <div className="mb-3 inline-flex w-fit items-center gap-2 rounded-full border border-primary/25 bg-primary/10 px-3 py-1 text-xs font-medium text-primary">
            <SparklesIcon className="size-3.5" aria-hidden="true" />
            <span>Canova Study Workspace</span>
          </div>
          <h1 className="aui-thread-welcome-message-inner fade-in slide-in-from-bottom-1 animate-in fill-mode-both text-balance font-semibold text-2xl tracking-tight duration-200 sm:text-3xl">
            Hi, I&apos;m Canova
          </h1>
          <p className="aui-thread-welcome-message-inner fade-in slide-in-from-bottom-1 mt-1.5 animate-in fill-mode-both text-base text-muted-foreground delay-75 duration-200">
            Ask questions about your uploaded notes, inspect step-by-step sources, or switch to Quiz &amp; Stats to test yourself.
          </p>
        </div>
      </div>
      <ThreadSuggestions />
    </div>
  );
};

const ThreadSuggestions: FC = () => {
  const aui = useAui();

  return (
    <div className="aui-thread-welcome-suggestions grid w-full @md:grid-cols-2 gap-2.5 pb-4">
      {STARTER_SUGGESTIONS.map((item) => (
        <div
          key={item.title}
          className="aui-thread-welcome-suggestion-display fade-in slide-in-from-bottom-2 animate-in fill-mode-both duration-200"
        >
          <Button
            type="button"
            variant="ghost"
            onClick={() => aui.thread().append(item.prompt)}
            className="aui-thread-welcome-suggestion h-auto w-full flex-col items-start justify-start gap-1 rounded-2xl border bg-card/70 px-4 py-3.5 text-left text-sm transition-all duration-200 hover:border-primary/45 hover:bg-accent/70 focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span className="aui-thread-welcome-suggestion-text-1 font-medium text-foreground">
              {item.title}
            </span>
            <span className="aui-thread-welcome-suggestion-text-2 text-xs text-muted-foreground">
              {item.label}
            </span>
          </Button>
        </div>
      ))}
    </div>
  );
};

const Composer: FC<ThreadProps> = ({
  mode = "agent",
  onModeChange,
  filesCount = 0,
  uploading = false,
  ingesting = false,
  actionBanner = null,
  onUploadAndIngest,
  onOpenKnowledgeBase,
}) => {
  const [dragging, setDragging] = React.useState(false);

  const handleDrop = React.useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      if (!onUploadAndIngest) return;
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        e.preventDefault();
        setDragging(false);
        void onUploadAndIngest(e.dataTransfer.files);
      }
    },
    [onUploadAndIngest]
  );

  return (
    <div
      className="flex w-full flex-col gap-2"
      onDragOver={(e) => {
        if (onUploadAndIngest && e.dataTransfer.types.includes("Files")) {
          e.preventDefault();
          setDragging(true);
        }
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      {(uploading || ingesting || actionBanner) && (
        <div
          role="status"
          aria-live="polite"
          className={cn(
            "flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs",
            uploading || ingesting
              ? "border-primary/30 bg-primary/10 text-foreground"
              : actionBanner?.type === "error"
                ? "border-destructive/40 bg-destructive/10 text-destructive"
                : "border-emerald-500/30 bg-emerald-500/10 text-emerald-400"
          )}
        >
          {(uploading || ingesting) && (
            <Loader2Icon className="size-3.5 animate-spin text-primary" aria-hidden="true" />
          )}
          <span>
            {uploading
              ? "Uploading document(s)..."
              : ingesting
                ? "Updating document index..."
                : actionBanner?.text}
          </span>
        </div>
      )}
      <ComposerPrimitive.Root className="aui-composer-root relative flex w-full flex-col">
        <div
          className={cn(
            "aui-composer-attachment-dropzone flex w-full flex-col rounded-2xl border bg-card/80 px-1 pt-2 outline-none transition-shadow has-[textarea:focus-visible]:border-ring has-[textarea:focus-visible]:ring-2 has-[textarea:focus-visible]:ring-ring/20",
            dragging ? "border-dashed border-primary bg-primary/10" : "border-input"
          )}
        >
          <ComposerAttachments />
          <ComposerPrimitive.Input
            placeholder={
              mode === "agent"
                ? "Ask Canova anything about your notes, or drop files here..."
                : "Ask Canova strictly from your uploaded notes..."
            }
            className="aui-composer-input mb-1 max-h-32 min-h-14 w-full resize-none bg-transparent px-4 pt-2 pb-3 text-sm outline-none placeholder:text-muted-foreground focus-visible:ring-0"
            rows={1}
            autoFocus
            aria-label="Message input"
          />
          <ComposerAction
            mode={mode}
            onModeChange={onModeChange}
            filesCount={filesCount}
            uploading={uploading}
            ingesting={ingesting}
            onUploadAndIngest={onUploadAndIngest}
            onOpenKnowledgeBase={onOpenKnowledgeBase}
          />
        </div>
      </ComposerPrimitive.Root>
    </div>
  );
};

const ComposerAction: FC<ThreadProps> = ({
  mode = "agent",
  onModeChange,
  filesCount = 0,
  uploading = false,
  ingesting = false,
  onUploadAndIngest,
  onOpenKnowledgeBase,
}) => {
  const [menuOpen, setMenuOpen] = React.useState(false);
  const menuRef = React.useRef<HTMLDivElement>(null);
  const fileInputRef = React.useRef<HTMLInputElement>(null);

  React.useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen]);

  return (
    <div className="aui-composer-action-wrapper relative mx-2 mb-2 flex items-center justify-between gap-2">
      <div className="flex items-center gap-1.5">
        <div ref={menuRef} className="relative">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.txt,.md,.docx"
            className="hidden"
            aria-label="Upload course files"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0 && onUploadAndIngest) {
                void onUploadAndIngest(e.target.files);
                e.target.value = "";
              }
            }}
          />
          <TooltipIconButton
            tooltip="Add or manage files"
            side="top"
            type="button"
            variant="outline"
            size="icon"
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            aria-label="Upload or manage study files"
            disabled={uploading || ingesting}
            onClick={() => setMenuOpen((open) => !open)}
            className="size-8 rounded-full"
          >
            {uploading || ingesting ? (
              <Loader2Icon className="size-4 animate-spin" aria-hidden="true" />
            ) : (
              <PlusIcon className="size-4" aria-hidden="true" />
            )}
          </TooltipIconButton>

          {menuOpen && (
            <div
              role="menu"
              aria-label="File and knowledge base actions"
              className="absolute bottom-10 left-0 z-30 w-60 rounded-xl border bg-popover p-1.5 text-popover-foreground shadow-lg"
            >
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setMenuOpen(false);
                  fileInputRef.current?.click();
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs font-medium transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <UploadCloudIcon className="size-4 text-primary" aria-hidden="true" />
                <div>
                  <div>Upload & Index Files</div>
                  <div className="text-[11px] font-normal text-muted-foreground">
                    .pdf, .txt, .md, .docx
                  </div>
                </div>
              </button>
              {onOpenKnowledgeBase && (
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenKnowledgeBase();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs font-medium transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <FolderOpenIcon className="size-4 text-muted-foreground" aria-hidden="true" />
                  <div>
                    <div>Manage Documents</div>
                    <div className="text-[11px] font-normal text-muted-foreground">
                      {filesCount} uploaded file{filesCount === 1 ? "" : "s"}
                    </div>
                  </div>
                </button>
              )}
            </div>
          )}
        </div>

        <div
          role="group"
          aria-label="Assistant mode"
          className="inline-flex items-center rounded-full border border-border/70 bg-muted/50 p-0.5 text-[11px] font-medium"
        >
          <button
            type="button"
            aria-pressed={mode === "agent"}
            onClick={() => onModeChange?.("agent")}
            className={cn(
              "inline-flex items-center gap-1 rounded-full px-2.5 py-1 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              mode === "agent"
                ? "bg-primary text-primary-foreground shadow-xs"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <BotIcon className="size-3" aria-hidden="true" />
            <span>Assistant</span>
          </button>
          <button
            type="button"
            aria-pressed={mode === "rag"}
            onClick={() => onModeChange?.("rag")}
            className={cn(
              "inline-flex items-center gap-1 rounded-full px-2.5 py-1 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              mode === "rag"
                ? "bg-primary text-primary-foreground shadow-xs"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <SearchIcon className="size-3" aria-hidden="true" />
            <span>Notes Only</span>
          </button>
        </div>
      </div>
      <AuiIf condition={(s) => !s.thread.isRunning}>
        <ComposerPrimitive.Send asChild>
          <TooltipIconButton
            tooltip="Send message"
            side="bottom"
            type="submit"
            variant="default"
            size="icon"
            className="aui-composer-send size-8 rounded-full"
            aria-label="Send message"
          >
            <ArrowUpIcon className="aui-composer-send-icon size-4" />
          </TooltipIconButton>
        </ComposerPrimitive.Send>
      </AuiIf>
      <AuiIf condition={(s) => s.thread.isRunning}>
        <ComposerPrimitive.Cancel asChild>
          <Button
            type="button"
            variant="default"
            size="icon"
            className="aui-composer-cancel size-8 rounded-full"
            aria-label="Stop generating"
          >
            <SquareIcon className="aui-composer-cancel-icon size-3 fill-current" />
          </Button>
        </ComposerPrimitive.Cancel>
      </AuiIf>
    </div>
  );
};

const MessageError: FC = () => {
  return (
    <MessagePrimitive.Error>
      <ErrorPrimitive.Root className="aui-message-error-root mt-2 rounded-md border border-destructive bg-destructive/10 p-3 text-destructive text-sm dark:bg-destructive/5 dark:text-red-200">
        <ErrorPrimitive.Message className="aui-message-error-message line-clamp-2" />
      </ErrorPrimitive.Root>
    </MessagePrimitive.Error>
  );
};

const CanovaThinkingIndicator: FC = () => {
  return (
    <AuiIf
      condition={(s) =>
        s.message.status?.type === "running" &&
        !s.message.parts.some(
          (p) => p.type === "text" && p.text.trim().length > 0
        )
      }
    >
      <div
        role="status"
        aria-live="polite"
        className="canova-msg-enter inline-flex items-center gap-2.5 rounded-xl border border-primary/20 bg-card/70 px-3.5 py-2 text-xs text-muted-foreground shadow-xs"
      >
        <span className="flex items-center gap-1" aria-hidden="true">
          <span className="canova-dot-1 size-1.5 rounded-full bg-primary" />
          <span className="canova-dot-2 size-1.5 rounded-full bg-primary" />
          <span className="canova-dot-3 size-1.5 rounded-full bg-primary" />
        </span>
        <span className="bg-gradient-to-r from-primary/70 via-foreground to-primary/70 bg-[length:200%_100%] bg-clip-text font-medium text-transparent animate-shimmer">
          Canova is thinking...
        </span>
      </div>
    </AuiIf>
  );
};

const AssistantMessage: FC = () => {
  return (
    <MessagePrimitive.Root
      className="aui-assistant-message-root canova-msg-enter relative mx-auto w-full max-w-(--thread-max-width) py-3"
      data-role="assistant"
    >
      <div className="aui-assistant-message-content wrap-break-word px-2 text-foreground leading-relaxed">
        <CanovaThinkingIndicator />
        <MessagePrimitive.Parts
          components={{
            Text: MarkdownText,
            Reasoning,
            ReasoningGroup,
            tools: { Fallback: ToolFallback },
          }}
        />
        <MessageError />
      </div>

      <div className="aui-assistant-message-footer mt-1 ml-2 flex">
        <BranchPicker />
        <AssistantActionBar />
      </div>
    </MessagePrimitive.Root>
  );
};

const AssistantActionBar: FC = () => {
  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="not-last"
      autohideFloat="single-branch"
      className="aui-assistant-action-bar-root col-start-3 row-start-2 -ml-1 flex gap-1 text-muted-foreground data-floating:absolute data-floating:rounded-md data-floating:border data-floating:bg-background data-floating:p-1 data-floating:shadow-sm"
    >
      <ActionBarPrimitive.Copy asChild>
        <TooltipIconButton tooltip="Copy">
          <AuiIf condition={(s) => s.message.isCopied}>
            <CheckIcon />
          </AuiIf>
          <AuiIf condition={(s) => !s.message.isCopied}>
            <CopyIcon />
          </AuiIf>
        </TooltipIconButton>
      </ActionBarPrimitive.Copy>
      <ActionBarPrimitive.Reload asChild>
        <TooltipIconButton tooltip="Refresh">
          <RefreshCwIcon />
        </TooltipIconButton>
      </ActionBarPrimitive.Reload>
      <ActionBarMorePrimitive.Root>
        <ActionBarMorePrimitive.Trigger asChild>
          <TooltipIconButton
            tooltip="More"
            className="data-[state=open]:bg-accent"
          >
            <MoreHorizontalIcon />
          </TooltipIconButton>
        </ActionBarMorePrimitive.Trigger>
        <ActionBarMorePrimitive.Content
          side="bottom"
          align="start"
          className="aui-action-bar-more-content z-50 min-w-32 overflow-hidden rounded-md border bg-popover p-1 text-popover-foreground shadow-md"
        >
          <ActionBarPrimitive.ExportMarkdown asChild>
            <ActionBarMorePrimitive.Item className="aui-action-bar-more-item flex cursor-pointer select-none items-center gap-2 rounded-sm px-2 py-1.5 text-sm outline-none hover:bg-accent hover:text-accent-foreground focus:bg-accent focus:text-accent-foreground">
              <DownloadIcon className="size-4" />
              Export as Markdown
            </ActionBarMorePrimitive.Item>
          </ActionBarPrimitive.ExportMarkdown>
        </ActionBarMorePrimitive.Content>
      </ActionBarMorePrimitive.Root>
    </ActionBarPrimitive.Root>
  );
};

const UserMessage: FC = () => {
  return (
    <MessagePrimitive.Root
      className="aui-user-message-root canova-msg-enter mx-auto grid w-full max-w-(--thread-max-width) auto-rows-auto grid-cols-[minmax(72px,1fr)_auto] content-start gap-y-2 px-2 py-3 [&:where(>*)]:col-start-2"
      data-role="user"
    >
      <UserMessageAttachments />

      <div className="aui-user-message-content-wrapper relative col-start-2 min-w-0">
        <div className="aui-user-message-content wrap-break-word rounded-2xl bg-muted px-4 py-2.5 text-foreground">
          <MessagePrimitive.Parts />
        </div>
        <div className="aui-user-action-bar-wrapper absolute top-1/2 left-0 -translate-x-full -translate-y-1/2 pr-2">
          <UserActionBar />
        </div>
      </div>

      <BranchPicker className="aui-user-branch-picker col-span-full col-start-1 row-start-3 -mr-1 justify-end" />
    </MessagePrimitive.Root>
  );
};

const UserActionBar: FC = () => {
  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="not-last"
      className="aui-user-action-bar-root flex flex-col items-end"
    >
      <ActionBarPrimitive.Edit asChild>
        <TooltipIconButton tooltip="Edit" className="aui-user-action-edit p-4">
          <PencilIcon />
        </TooltipIconButton>
      </ActionBarPrimitive.Edit>
    </ActionBarPrimitive.Root>
  );
};

const EditComposer: FC = () => {
  return (
    <MessagePrimitive.Root className="aui-edit-composer-wrapper mx-auto flex w-full max-w-(--thread-max-width) flex-col px-2 py-3">
      <ComposerPrimitive.Root className="aui-edit-composer-root ml-auto flex w-full max-w-[85%] flex-col rounded-2xl bg-muted">
        <ComposerPrimitive.Input
          className="aui-edit-composer-input min-h-14 w-full resize-none bg-transparent p-4 text-foreground text-sm outline-none"
          autoFocus
        />
        <div className="aui-edit-composer-footer mx-3 mb-3 flex items-center gap-2 self-end">
          <ComposerPrimitive.Cancel asChild>
            <Button variant="ghost" size="sm">
              Cancel
            </Button>
          </ComposerPrimitive.Cancel>
          <ComposerPrimitive.Send asChild>
            <Button size="sm">Update</Button>
          </ComposerPrimitive.Send>
        </div>
      </ComposerPrimitive.Root>
    </MessagePrimitive.Root>
  );
};

const BranchPicker: FC<BranchPickerPrimitive.Root.Props> = ({
  className,
  ...rest
}) => {
  return (
    <BranchPickerPrimitive.Root
      hideWhenSingleBranch
      className={cn(
        "aui-branch-picker-root mr-2 -ml-2 inline-flex items-center text-muted-foreground text-xs",
        className,
      )}
      {...rest}
    >
      <BranchPickerPrimitive.Previous asChild>
        <TooltipIconButton tooltip="Previous">
          <ChevronLeftIcon />
        </TooltipIconButton>
      </BranchPickerPrimitive.Previous>
      <span className="aui-branch-picker-state font-medium">
        <BranchPickerPrimitive.Number /> / <BranchPickerPrimitive.Count />
      </span>
      <BranchPickerPrimitive.Next asChild>
        <TooltipIconButton tooltip="Next">
          <ChevronRightIcon />
        </TooltipIconButton>
      </BranchPickerPrimitive.Next>
    </BranchPickerPrimitive.Root>
  );
};
