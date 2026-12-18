"use client";

import * as React from "react";
import { SparklesIcon, Trash2Icon } from "lucide-react";
import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarRail,
} from "@/components/ui/sidebar";
import { ThreadList } from "@/components/assistant-ui/thread-list";
import { cn } from "@/lib/utils";

interface RagSidebarProps extends React.ComponentProps<typeof Sidebar> {
  onClearHistory?: () => Promise<void>;
  clearingHistory?: boolean;
}

export function RagSidebar({
  onClearHistory,
  clearingHistory = false,
  ...props
}: RagSidebarProps) {
  const [confirmClear, setConfirmClear] = React.useState(false);

  React.useEffect(() => {
    if (!confirmClear) return;
    const timer = window.setTimeout(() => setConfirmClear(false), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmClear]);

  const handleClearClick = React.useCallback(async () => {
    if (!onClearHistory || clearingHistory) return;
    if (!confirmClear) {
      setConfirmClear(true);
      return;
    }
    setConfirmClear(false);
    await onClearHistory();
  }, [onClearHistory, clearingHistory, confirmClear]);

  return (
    <Sidebar {...props}>
      <SidebarHeader className="border-b border-sidebar-border px-3 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <SparklesIcon className="size-4" aria-hidden="true" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-semibold tracking-tight">
              Canova
            </div>
            <div className="truncate text-xs text-muted-foreground">
              Study Assistant
            </div>
          </div>
        </div>
      </SidebarHeader>

      <SidebarContent className="px-1 py-2">
        <SidebarGroup className="py-1">
          <div className="flex items-center justify-between px-2">
            <SidebarGroupLabel className="px-0 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
              Conversations
            </SidebarGroupLabel>
            {onClearHistory && (
              <button
                type="button"
                disabled={clearingHistory}
                onClick={() => void handleClearClick()}
                title={
                  confirmClear
                    ? "Click again to delete all chat history"
                    : "Delete all chat history"
                }
                aria-label={
                  confirmClear
                    ? "Confirm delete all chat history"
                    : "Clear chat history"
                }
                className={cn(
                  "inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50",
                  confirmClear
                    ? "bg-destructive/15 text-destructive hover:bg-destructive/25"
                    : "text-muted-foreground hover:bg-accent hover:text-foreground"
                )}
              >
                <Trash2Icon className="size-3" aria-hidden="true" />
                <span>
                  {clearingHistory
                    ? "Clearing..."
                    : confirmClear
                      ? "Confirm?"
                      : "Clear"}
                </span>
              </button>
            )}
          </div>
          <SidebarGroupContent className="mt-1 px-1">
            <ThreadList />
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarRail />
    </Sidebar>
  );
}
