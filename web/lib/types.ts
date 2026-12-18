export type AssistantMode = "agent" | "rag";

export interface StatusResponse {
  target: string;
  collection_name: string;
  collection_exists: boolean;
  points_count: number;
  llm_model: string;
  embed_model: string;
  files_count: number;
  db_backend?: string;
  db_connected?: boolean;
}

export interface ThreadRecord {
  remoteId: string;
  externalId?: string | null;
  status: "regular" | "archived";
  title?: string;
  mode?: AssistantMode;
  updatedAt?: string;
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

export type QuizDifficulty = "easy" | "medium" | "hard";

export interface QuizQuestion {
  id: string;
  question: string;
  options: string[];
  topic_tag: string;
  source_file: string;
  page_label: string | null;
}

export interface GeneratedQuiz {
  quiz_id: string;
  title: string;
  topic: string;
  difficulty: QuizDifficulty;
  source_file: string | null;
  created_at: string;
  questions: QuizQuestion[];
}

export interface TopicStat {
  topic_tag: string;
  correct: number;
  total: number;
  accuracy_pct: number;
}

export interface SourceStat {
  source_file: string;
  correct: number;
  total: number;
  accuracy_pct: number;
}

export interface QuizAttemptSummary {
  attempt_id: string;
  quiz_id: string;
  title: string;
  topic?: string;
  difficulty: QuizDifficulty;
  source_file?: string | null;
  completed_at: string;
  score: number;
  total: number;
  accuracy_pct: number;
  grade_label?: string;
  duration_seconds: number;
  avg_seconds_per_question?: number;
  topic_breakdown?: TopicStat[];
  source_breakdown?: SourceStat[];
  weak_topics?: string[];
}

export interface QuizQuestionResult {
  id: string;
  question: string;
  options: string[];
  selected_index: number | null;
  correct_index: number;
  is_correct: boolean;
  explanation: string;
  topic_tag: string;
  source_file: string;
  page_label: string | null;
}

export interface AggregateQuizStats {
  total_quizzes: number;
  total_questions_answered: number;
  total_correct: number;
  overall_accuracy_pct: number;
  best_score_pct: number;
  avg_duration_seconds: number;
  passing_streak: number;
  topic_mastery: TopicStat[];
  recent_attempts: QuizAttemptSummary[];
}

export interface QuizSubmitResponse {
  attempt: QuizAttemptSummary;
  question_results: QuizQuestionResult[];
  aggregate_stats: AggregateQuizStats;
}
