"use client";

import * as React from "react";
import {
  RuntimeAdapterProvider,
  useAui,
  type ExportedMessageRepositoryItem,
  type ThreadHistoryAdapter,
  type ThreadMessage,
} from "@assistant-ui/react";
import type { RemoteThreadListAdapter } from "@assistant-ui/core";
import { createAssistantStream } from "assistant-stream";
import {
  appendThreadMessage,
  createThread,
  deleteThread,
  fetchThread,
  fetchThreadMessages,
  fetchThreads,
  updateThread,
} from "@/lib/api";

function extractTitleFromMessages(messages: readonly ThreadMessage[]): string {
  const firstUser = messages.find((m) => m.role === "user");
  const text =
    firstUser?.content
      .filter((p) => p.type === "text")
      .map((p) => p.text)
      .join(" ")
      .replace(/\s+/g, " ")
      .trim() ?? "";
  if (!text) return "New Conversation";
  return text.length > 44 ? `${text.slice(0, 44).trimEnd()}...` : text;
}

function ThreadHistoryProvider({ children }: React.PropsWithChildren) {
  const aui = useAui();

  const history = React.useMemo<ThreadHistoryAdapter>(
    () => ({
      async load() {
        const remoteId = aui.threadListItem().getState().remoteId;
        if (!remoteId) return { messages: [] };
        try {
          const res = await fetchThreadMessages(remoteId);
          return {
            headId: res.headId ?? undefined,
            messages: (res.messages ?? []) as ExportedMessageRepositoryItem[],
          };
        } catch {
          return { messages: [] };
        }
      },
      async append(item) {
        const { remoteId } = await aui.threadListItem().initialize();
        await appendThreadMessage(remoteId, {
          parentId: item.parentId ?? null,
          message: item.message,
        });
      },
    }),
    [aui]
  );

  const adapters = React.useMemo(() => ({ history }), [history]);
  return (
    <RuntimeAdapterProvider adapters={adapters}>
      {children}
    </RuntimeAdapterProvider>
  );
}

export function createCanovaThreadListAdapter(): RemoteThreadListAdapter {
  return {
    unstable_Provider: ThreadHistoryProvider,

    async list() {
      try {
        const threads = await fetchThreads();
        return {
          threads: threads.map((t) => ({
            remoteId: t.remoteId,
            externalId: t.externalId ?? undefined,
            status: t.status,
            title: t.title,
          })),
        };
      } catch {
        return { threads: [] };
      }
    },

    async initialize(threadId) {
      const created = await createThread(threadId);
      return {
        remoteId: created.remoteId,
        externalId: created.externalId ?? undefined,
      };
    },

    async rename(remoteId, newTitle) {
      await updateThread(remoteId, { title: newTitle });
    },

    async archive(remoteId) {
      await updateThread(remoteId, { status: "archived" });
    },

    async unarchive(remoteId) {
      await updateThread(remoteId, { status: "regular" });
    },

    async delete(remoteId) {
      try {
        await deleteThread(remoteId);
      } catch {
        // Ignore when thread was already cleared in bulk
      }
    },

    async fetch(threadId) {
      const found = await fetchThread(threadId);
      return {
        remoteId: found.remoteId,
        externalId: found.externalId ?? undefined,
        status: found.status,
        title: found.title,
      };
    },

    async generateTitle(remoteId, messages) {
      const title = extractTitleFromMessages(messages);
      await updateThread(remoteId, { title });
      return createAssistantStream((controller) => {
        controller.appendText(title);
      });
    },
  };
}
