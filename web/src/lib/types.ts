export type AssistantMode = "agent" | "rag";

export interface StatusResponse {
  target: string;
  collection_name: string;
  collection_exists: boolean;
  points_count: number;
  llm_model: string;
  embed_model: string;
  files_count: number;
}

export interface FileItem {
  name: string;
  size_bytes: number;
}

export interface ToolTrace {
  tool_name: string;
  tool_kwargs: Record<string, unknown>;
  output: string;
}

export interface SourceSnippet {
  file_name: string;
  score: number | null;
  text: string;
}

export interface ChatResponse {
  session_id: string;
  mode: AssistantMode;
  answer: string;
  tool_calls: ToolTrace[];
  sources: SourceSnippet[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  tool_calls?: ToolTrace[];
  sources?: SourceSnippet[];
  pending?: boolean;
  error?: boolean;
}
