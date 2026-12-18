"use client";

import * as React from "react";
import {
  AlertCircleIcon,
  AwardIcon,
  BarChart3Icon,
  BookOpenIcon,
  CheckCircle2Icon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ClockIcon,
  FlameIcon,
  Loader2Icon,
  MessageSquareIcon,
  RotateCcwIcon,
  SparklesIcon,
  TargetIcon,
  Trash2Icon,
  XCircleIcon,
} from "lucide-react";
import { MathMarkdown } from "@/components/math-markdown";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  clearQuizStats,
  fetchQuizStats,
  generateQuiz,
  submitQuiz,
} from "@/lib/api";
import type {
  AggregateQuizStats,
  FileItem,
  GeneratedQuiz,
  QuizDifficulty,
  QuizSubmitResponse,
  StatusResponse,
} from "@/lib/types";
import { cn } from "@/lib/utils";

interface QuizPanelProps {
  files: FileItem[];
  status: StatusResponse | null;
  onAskTutor: (prompt: string) => void;
}

const QUESTION_COUNTS = [3, 5, 8, 10] as const;
const DIFFICULTIES: { value: QuizDifficulty; label: string; hint: string }[] = [
  { value: "easy", label: "Easy", hint: "Recall & definitions" },
  { value: "medium", label: "Medium", hint: "Concepts & formulas" },
  { value: "hard", label: "Hard", hint: "Multi-step & edge cases" },
];
const OPTION_LETTERS = ["A", "B", "C", "D"] as const;

function formatDuration(seconds: number): string {
  const rounded = Math.max(0, Math.round(seconds));
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function barColorClass(pct: number): string {
  if (pct >= 80) return "bg-emerald-500";
  if (pct >= 60) return "bg-amber-500";
  return "bg-rose-500";
}

function gradeBadgeClass(pct: number): string {
  if (pct >= 80)
    return "border-emerald-500/30 bg-emerald-500/15 text-emerald-400";
  if (pct >= 60) return "border-amber-500/30 bg-amber-500/15 text-amber-400";
  return "border-rose-500/30 bg-rose-500/15 text-rose-400";
}

function strokeColorClass(pct: number): string {
  if (pct >= 80) return "text-emerald-500";
  if (pct >= 60) return "text-amber-500";
  return "text-rose-500";
}

function ScoreGauge({
  accuracyPct,
  score,
  total,
}: {
  accuracyPct: number;
  score: number;
  total: number;
}) {
  const radius = 38;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, accuracyPct));
  const offset = circumference - (clamped / 100) * circumference;

  return (
    <div
      role="img"
      aria-label={`Quiz score ${score} out of ${total}, ${accuracyPct}% accuracy (target 70%)`}
      className="relative flex size-24 shrink-0 items-center justify-center"
    >
      <svg className="size-24 -rotate-90" viewBox="0 0 96 96" aria-hidden="true">
        <circle
          cx="48"
          cy="48"
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth="8"
          className="text-muted"
        />
        <circle
          cx="48"
          cy="48"
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          className={cn("transition-all duration-500", strokeColorClass(clamped))}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        <span className="text-lg font-bold tabular-nums leading-none">
          {Math.round(clamped)}%
        </span>
        <span className="mt-1 text-[10px] font-mono text-muted-foreground">
          {score}/{total}
        </span>
      </div>
    </div>
  );
}

export function QuizPanel({ files, status, onAskTutor }: QuizPanelProps) {
  const [topic, setTopic] = React.useState("");
  const [numQuestions, setNumQuestions] = React.useState<number>(5);
  const [difficulty, setDifficulty] = React.useState<QuizDifficulty>("medium");
  const [sourceFile, setSourceFile] = React.useState<string>("");

  const [generating, setGenerating] = React.useState(false);
  const [submitting, setSubmitting] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const [activeQuiz, setActiveQuiz] = React.useState<GeneratedQuiz | null>(null);
  const [currentIdx, setCurrentIdx] = React.useState(0);
  const [answers, setAnswers] = React.useState<Record<string, number>>({});
  const [elapsedSeconds, setElapsedSeconds] = React.useState(0);

  const [result, setResult] = React.useState<QuizSubmitResponse | null>(null);
  const [reviewFilter, setReviewFilter] = React.useState<"all" | "missed">("all");
  const [stats, setStats] = React.useState<AggregateQuizStats | null>(null);
  const [clearingStats, setClearingStats] = React.useState(false);

  const loadStats = React.useCallback(async () => {
    try {
      const data = await fetchQuizStats();
      setStats(data);
    } catch {
      // Non-fatal if backend is temporarily unreachable
    }
  }, []);

  React.useEffect(() => {
    void loadStats();
  }, [loadStats]);

  React.useEffect(() => {
    if (!activeQuiz || result) return;
    const timer = window.setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [activeQuiz, result]);

  React.useEffect(() => {
    if (!activeQuiz || result) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      const q = activeQuiz.questions[currentIdx];
      if (!q) return;
      if (["1", "2", "3", "4"].includes(event.key)) {
        const optIdx = Number(event.key) - 1;
        setAnswers((prev) => ({ ...prev, [q.id]: optIdx }));
      } else if (event.key === "ArrowLeft") {
        setCurrentIdx((i) => Math.max(0, i - 1));
      } else if (event.key === "ArrowRight") {
        setCurrentIdx((i) => Math.min(activeQuiz.questions.length - 1, i + 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeQuiz, result, currentIdx]);

  const handleGenerate = React.useCallback(
    async (e?: React.FormEvent) => {
      e?.preventDefault();
      setError(null);
      setGenerating(true);
      try {
        const quiz = await generateQuiz({
          topic: topic.trim(),
          num_questions: numQuestions,
          difficulty,
          source_file: sourceFile || null,
        });
        setActiveQuiz(quiz);
        setResult(null);
        setAnswers({});
        setCurrentIdx(0);
        setElapsedSeconds(0);
        setReviewFilter("all");
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to generate quiz."
        );
      } finally {
        setGenerating(false);
      }
    },
    [topic, numQuestions, difficulty, sourceFile]
  );

  const handleSelectOption = React.useCallback(
    (questionId: string, optionIdx: number) => {
      setAnswers((prev) => ({ ...prev, [questionId]: optionIdx }));
    },
    []
  );

  const handleSubmit = React.useCallback(async () => {
    if (!activeQuiz) return;
    setError(null);
    setSubmitting(true);
    try {
      const graded = await submitQuiz({
        quiz_id: activeQuiz.quiz_id,
        answers,
        duration_seconds: elapsedSeconds,
      });
      setResult(graded);
      setStats(graded.aggregate_stats);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit quiz.");
    } finally {
      setSubmitting(false);
    }
  }, [activeQuiz, answers, elapsedSeconds]);

  const handleClearStats = React.useCallback(async () => {
    setClearingStats(true);
    try {
      const updated = await clearQuizStats();
      setStats(updated);
    } finally {
      setClearingStats(false);
    }
  }, []);

  const handleResetToBuilder = React.useCallback(() => {
    setActiveQuiz(null);
    setResult(null);
    setAnswers({});
    setCurrentIdx(0);
    setElapsedSeconds(0);
    setError(null);
  }, []);

  // View 3: Post-Quiz Results & Detailed Stats
  if (result && activeQuiz) {
    const { attempt, question_results, aggregate_stats } = result;
    const missedCount = attempt.total - attempt.score;
    const visibleResults =
      reviewFilter === "missed"
        ? question_results.filter((q) => !q.is_correct)
        : question_results;
    const weakTopics = attempt.weak_topics ?? [];

    return (
      <div className="h-full overflow-y-auto px-4 py-6 md:px-8">
        <div className="mx-auto max-w-4xl space-y-6">
          <div className="rounded-2xl border bg-card p-6 shadow-xs">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={cn(
                      "rounded-full border px-2.5 py-0.5 text-xs font-semibold",
                      gradeBadgeClass(attempt.accuracy_pct)
                    )}
                  >
                    {attempt.grade_label ?? "Completed"}
                  </span>
                  <span className="rounded-full border bg-muted/60 px-2.5 py-0.5 text-xs capitalize text-muted-foreground">
                    {attempt.difficulty}
                  </span>
                </div>
                <h2 className="text-xl font-semibold tracking-tight">
                  {attempt.title}
                </h2>
                <p className="text-xs text-muted-foreground">
                  {attempt.topic || "Mixed Course Review"} · {attempt.total}{" "}
                  questions
                </p>
              </div>
              <div className="flex items-center gap-4">
                <ScoreGauge
                  accuracyPct={attempt.accuracy_pct}
                  score={attempt.score}
                  total={attempt.total}
                />
                <div className="text-left sm:text-right">
                  <div className="text-xs text-muted-foreground">
                    Pass target: 70%
                  </div>
                  <div className="text-2xl font-bold tabular-nums tracking-tight">
                    {attempt.accuracy_pct}%
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {attempt.score} of {attempt.total} correct
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-muted">
              <div
                className={cn(
                  "h-full rounded-full transition-all duration-500",
                  barColorClass(attempt.accuracy_pct)
                )}
                style={{ width: `${Math.min(100, attempt.accuracy_pct)}%` }}
              />
            </div>

            <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border bg-background/60 p-3">
                <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <CheckCircle2Icon className="size-3.5 text-emerald-500" />
                  Score
                </div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  {attempt.score} / {attempt.total}
                </div>
              </div>
              <div className="rounded-xl border bg-background/60 p-3">
                <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <ClockIcon className="size-3.5 text-sky-400" />
                  Total Time
                </div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  {formatDuration(attempt.duration_seconds)}
                </div>
              </div>
              <div className="rounded-xl border bg-background/60 p-3">
                <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <TargetIcon className="size-3.5 text-amber-400" />
                  Pace
                </div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  {attempt.avg_seconds_per_question ?? 0}s / q
                </div>
              </div>
              <div className="rounded-xl border bg-background/60 p-3">
                <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <FlameIcon className="size-3.5 text-orange-400" />
                  Pass Streak
                </div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  {aggregate_stats.passing_streak} quiz
                  {aggregate_stats.passing_streak === 1 ? "" : "zes"}
                </div>
              </div>
            </div>

            <div className="mt-5 flex flex-wrap items-center gap-2">
              <Button onClick={handleResetToBuilder} variant="outline" size="sm">
                <ChevronLeftIcon className="mr-1.5 size-4" />
                New Quiz Setup
              </Button>
              <Button
                onClick={() => void handleGenerate()}
                disabled={generating}
                size="sm"
              >
                {generating ? (
                  <Loader2Icon className="mr-1.5 size-4 animate-spin" />
                ) : (
                  <RotateCcwIcon className="mr-1.5 size-4" />
                )}
                New Questions on Same Topic
              </Button>
              {weakTopics.length > 0 && (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() =>
                    onAskTutor(
                      `I just finished a quiz and missed questions on these topics: ${weakTopics.join(", ")}. Please explain them clearly using my course notes with file and page citations.`
                    )
                  }
                >
                  <MessageSquareIcon className="mr-1.5 size-4" />
                  Review Weak Topics with Canova
                </Button>
              )}
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-2xl border bg-card p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold">
                <BarChart3Icon className="size-4 text-muted-foreground" />
                Accuracy by Topic (This Quiz)
              </div>
              <div className="space-y-3">
                {(attempt.topic_breakdown ?? []).map((item) => (
                  <div key={item.topic_tag} className="space-y-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="truncate font-medium">
                        {item.topic_tag}
                      </span>
                      <span className="flex shrink-0 items-center gap-1.5 font-mono text-muted-foreground">
                        <span
                          className={cn(
                            "rounded px-1.5 py-0.5 text-[10px] font-sans font-semibold",
                            item.accuracy_pct >= 70
                              ? "bg-emerald-500/15 text-emerald-400"
                              : "bg-rose-500/15 text-rose-400"
                          )}
                        >
                          {item.accuracy_pct >= 70 ? "Strong" : "Review"}
                        </span>
                        {item.correct}/{item.total} ({item.accuracy_pct}%)
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                      <div
                        className={cn(
                          "h-full rounded-full",
                          barColorClass(item.accuracy_pct)
                        )}
                        style={{ width: `${item.accuracy_pct}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border bg-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <AwardIcon className="size-4 text-muted-foreground" />
                  Cumulative Study Stats
                </div>
                <span className="text-xs text-muted-foreground">
                  {aggregate_stats.total_quizzes} quiz
                  {aggregate_stats.total_quizzes === 1 ? "" : "zes"} total
                </span>
              </div>
              <div className="mb-4 grid grid-cols-3 gap-2 text-center">
                <div className="rounded-lg border bg-background/60 p-2">
                  <div className="text-[11px] text-muted-foreground">
                    Avg Accuracy
                  </div>
                  <div className="text-sm font-semibold tabular-nums">
                    {aggregate_stats.overall_accuracy_pct}%
                  </div>
                </div>
                <div className="rounded-lg border bg-background/60 p-2">
                  <div className="text-[11px] text-muted-foreground">Best</div>
                  <div className="text-sm font-semibold tabular-nums">
                    {aggregate_stats.best_score_pct}%
                  </div>
                </div>
                <div className="rounded-lg border bg-background/60 p-2">
                  <div className="text-[11px] text-muted-foreground">
                    Answered
                  </div>
                  <div className="text-sm font-semibold tabular-nums">
                    {aggregate_stats.total_correct}/
                    {aggregate_stats.total_questions_answered}
                  </div>
                </div>
              </div>
              {aggregate_stats.recent_attempts.length > 0 && (
                <div>
                  <div className="mb-2 flex items-center justify-between text-[11px] font-medium text-muted-foreground">
                    <span>Recent Score Trend</span>
                    <span className="font-mono">Dashed = 70% pass</span>
                  </div>
                  <div className="relative flex h-28 items-end gap-1.5 rounded-lg border bg-background/40 p-2.5">
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-x-2 border-t border-dashed border-muted-foreground/40"
                      style={{ bottom: "calc(0.625rem + (100% - 1.25rem) * 0.7)" }}
                    />
                    {aggregate_stats.recent_attempts.map((rec) => (
                      <div
                        key={rec.attempt_id}
                        tabIndex={0}
                        aria-label={`${rec.title}: ${rec.accuracy_pct}%, ${rec.score} of ${rec.total}`}
                        className="group relative flex h-full flex-1 flex-col items-center justify-end rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                        title={`${rec.title}: ${rec.accuracy_pct}% (${rec.score}/${rec.total})`}
                      >
                        <div
                          className={cn(
                            "w-full max-w-6 rounded-t-sm transition-all",
                            rec.attempt_id === attempt.attempt_id
                              ? "ring-2 ring-primary/60 " +
                                  barColorClass(rec.accuracy_pct)
                              : barColorClass(rec.accuracy_pct) + " opacity-75"
                          )}
                          style={{
                            height: `${Math.max(10, rec.accuracy_pct)}%`,
                          }}
                        />
                        <span className="mt-1 text-[9px] font-mono text-muted-foreground">
                          {Math.round(rec.accuracy_pct)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-semibold">
                Question-by-Question Review
              </h3>
              <div className="flex items-center gap-1 rounded-lg bg-muted p-1 text-xs">
                <button
                  type="button"
                  aria-pressed={reviewFilter === "all"}
                  onClick={() => setReviewFilter("all")}
                  className={cn(
                    "rounded-md px-2.5 py-1 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    reviewFilter === "all"
                      ? "bg-primary text-primary-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  All ({attempt.total})
                </button>
                <button
                  type="button"
                  aria-pressed={reviewFilter === "missed"}
                  onClick={() => setReviewFilter("missed")}
                  className={cn(
                    "rounded-md px-2.5 py-1 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    reviewFilter === "missed"
                      ? "bg-primary text-primary-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  Missed ({missedCount})
                </button>
              </div>
            </div>

            {visibleResults.length === 0 ? (
              <div className="rounded-xl border bg-card p-6 text-center text-sm text-muted-foreground">
                No missed questions in this quiz. Nice work!
              </div>
            ) : (
              visibleResults.map((q, idx) => (
                <div
                  key={q.id}
                  className={cn(
                    "rounded-2xl border bg-card p-5",
                    q.is_correct
                      ? "border-emerald-500/25"
                      : "border-rose-500/30"
                  )}
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {q.is_correct ? (
                        <CheckCircle2Icon className="size-4 text-emerald-500" />
                      ) : (
                        <XCircleIcon className="size-4 text-rose-500" />
                      )}
                      <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                        Question {idx + 1} · {q.topic_tag}
                      </span>
                    </div>
                    <span className="rounded-full border bg-muted/50 px-2.5 py-0.5 font-mono text-[11px] text-muted-foreground">
                      {q.source_file}
                      {q.page_label ? ` · p. ${q.page_label}` : ""}
                    </span>
                  </div>

                  <MathMarkdown
                    content={q.question}
                    className="mb-3 text-sm font-medium"
                  />

                  <div className="grid gap-2 sm:grid-cols-2">
                    {q.options.map((opt, optIdx) => {
                      const isCorrect = optIdx === q.correct_index;
                      const isChosen = optIdx === q.selected_index;
                      return (
                        <div
                          key={`${q.id}-${optIdx}`}
                          className={cn(
                            "flex items-start gap-2 rounded-xl border px-3 py-2 text-xs",
                            isCorrect
                              ? "border-emerald-500/40 bg-emerald-500/10 text-foreground"
                              : isChosen
                                ? "border-rose-500/40 bg-rose-500/10 text-foreground"
                                : "border-border/60 bg-background/40 text-muted-foreground"
                          )}
                        >
                          <span className="mt-0.5 font-mono font-semibold">
                            {OPTION_LETTERS[optIdx]}.
                          </span>
                          <div className="min-w-0 flex-1">
                            <MathMarkdown content={opt} />
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <div className="mt-3 rounded-xl border border-border/60 bg-muted/35 p-3 text-xs text-muted-foreground">
                    <span className="font-semibold text-foreground">
                      Explanation:{" "}
                    </span>
                    <MathMarkdown
                      content={q.explanation}
                      className="inline text-xs"
                    />
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    );
  }

  // View 2: Interactive Quiz Runner
  if (activeQuiz) {
    const questions = activeQuiz.questions;
    const question = questions[currentIdx];
    const answeredCount = Object.keys(answers).length;
    const selected = answers[question.id];

    return (
      <div className="h-full overflow-y-auto px-4 py-6 md:px-8">
        <div className="mx-auto max-w-3xl space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-semibold tracking-tight">
                  {activeQuiz.title}
                </h2>
                <span className="rounded-full border bg-muted/60 px-2 py-0.5 text-[11px] capitalize text-muted-foreground">
                  {activeQuiz.difficulty}
                </span>
              </div>
              <p className="text-xs text-muted-foreground">
                Question {currentIdx + 1} of {questions.length} ·{" "}
                {answeredCount} answered
              </p>
            </div>

            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1.5 rounded-full border bg-card px-3 py-1 font-mono text-xs">
                <ClockIcon className="size-3.5 text-muted-foreground" />
                {formatDuration(elapsedSeconds)}
              </div>
              <Button
                variant="ghost"
                size="sm"
                onClick={handleResetToBuilder}
                className="text-xs"
              >
                Exit
              </Button>
            </div>
          </div>

          <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
            <div
              className="h-full rounded-full bg-primary transition-all duration-300"
              style={{
                width: `${((currentIdx + 1) / questions.length) * 100}%`,
              }}
            />
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              <AlertCircleIcon className="size-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="rounded-2xl border bg-card p-6 shadow-xs">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="rounded-md bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">
                {question.topic_tag}
              </span>
              <span className="font-mono text-[11px] text-muted-foreground">
                {question.source_file}
                {question.page_label ? ` · p. ${question.page_label}` : ""}
              </span>
            </div>

            <MathMarkdown
              content={question.question}
              className="mb-5 text-base font-medium"
            />

            <div className="space-y-2.5">
              {question.options.map((opt, optIdx) => {
                const isSelected = selected === optIdx;
                return (
                  <button
                    key={`${question.id}-opt-${optIdx}`}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => handleSelectOption(question.id, optIdx)}
                    className={cn(
                      "flex w-full items-start gap-3 rounded-xl border px-4 py-3 text-left text-sm transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      isSelected
                        ? "border-primary bg-primary/15 ring-1 ring-primary"
                        : "border-border bg-background/50 hover:border-primary/45 hover:bg-accent/50"
                    )}
                  >
                    <span
                      className={cn(
                        "mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-full border font-mono text-xs font-semibold",
                        isSelected
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-border text-muted-foreground"
                      )}
                    >
                      {OPTION_LETTERS[optIdx]}
                    </span>
                    <div className="min-w-0 flex-1">
                      <MathMarkdown content={opt} />
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <Button
              variant="outline"
              size="sm"
              disabled={currentIdx === 0}
              onClick={() => setCurrentIdx((i) => Math.max(0, i - 1))}
            >
              <ChevronLeftIcon className="mr-1 size-4" />
              Previous
            </Button>

            <div className="flex flex-wrap items-center justify-center gap-1.5">
              {questions.map((q, idx) => {
                const hasAnswer = answers[q.id] !== undefined;
                const isCurrent = idx === currentIdx;
                return (
                  <button
                    key={q.id}
                    type="button"
                    aria-current={isCurrent ? "step" : undefined}
                    onClick={() => setCurrentIdx(idx)}
                    className={cn(
                      "size-8 rounded-md font-mono text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      isCurrent
                        ? "bg-primary text-primary-foreground"
                        : hasAnswer
                          ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-400"
                          : "border bg-card text-muted-foreground hover:bg-muted"
                    )}
                    aria-label={`Go to question ${idx + 1}${hasAnswer ? " (answered)" : ""}`}
                  >
                    {idx + 1}
                  </button>
                );
              })}
            </div>

            {currentIdx < questions.length - 1 ? (
              <Button
                size="sm"
                onClick={() =>
                  setCurrentIdx((i) => Math.min(questions.length - 1, i + 1))
                }
              >
                Next
                <ChevronRightIcon className="ml-1 size-4" />
              </Button>
            ) : (
              <Button
                size="sm"
                disabled={submitting || answeredCount === 0}
                onClick={() => void handleSubmit()}
              >
                {submitting ? (
                  <Loader2Icon className="mr-1.5 size-4 animate-spin" />
                ) : (
                  <CheckCircle2Icon className="mr-1.5 size-4" />
                )}
                Submit Quiz ({answeredCount}/{questions.length})
              </Button>
            )}
          </div>
        </div>
      </div>
    );
  }

  // View 1: Quiz Maker Builder + Study Stats Overview
  const hasVectors = (status?.points_count ?? 0) > 0;

  return (
    <div className="h-full overflow-y-auto px-4 py-6 md:px-8">
      <div className="mx-auto max-w-4xl space-y-6">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <SparklesIcon className="size-5 text-primary" />
            <h1 className="text-2xl font-semibold tracking-tight">
              Quiz &amp; Study Stats
            </h1>
          </div>
          <p className="text-sm text-muted-foreground">
            Generate practice quizzes directly from your uploaded notes and track
            your accuracy over time.
          </p>
        </div>

        {stats && stats.total_quizzes > 0 && (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-2xl border bg-card p-4">
              <div className="text-xs text-muted-foreground">Quizzes Taken</div>
              <div className="mt-1 text-2xl font-bold tabular-nums">
                {stats.total_quizzes}
              </div>
            </div>
            <div className="rounded-2xl border bg-card p-4">
              <div className="text-xs text-muted-foreground">
                Overall Accuracy
              </div>
              <div className="mt-1 text-2xl font-bold tabular-nums">
                {stats.overall_accuracy_pct}%
              </div>
              <div className="text-[11px] text-muted-foreground">
                {stats.total_correct}/{stats.total_questions_answered} correct
              </div>
            </div>
            <div className="rounded-2xl border bg-card p-4">
              <div className="text-xs text-muted-foreground">Best Score</div>
              <div className="mt-1 text-2xl font-bold tabular-nums">
                {stats.best_score_pct}%
              </div>
            </div>
            <div className="rounded-2xl border bg-card p-4">
              <div className="text-xs text-muted-foreground">Pass Streak</div>
              <div className="mt-1 flex items-center gap-1.5 text-2xl font-bold tabular-nums">
                <FlameIcon className="size-5 text-orange-400" />
                {stats.passing_streak}
              </div>
            </div>
          </div>
        )}

        <form
          onSubmit={(e) => void handleGenerate(e)}
          className="rounded-2xl border bg-card p-6 shadow-xs space-y-5"
        >
          <div className="flex items-center gap-2 text-sm font-semibold">
            <BookOpenIcon className="size-4 text-muted-foreground" />
            Configure Quiz
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-1.5">
              <label
                htmlFor="quiz-topic"
                className="text-xs font-medium text-muted-foreground"
              >
                Focus Topic (optional)
              </label>
              <Input
                id="quiz-topic"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                placeholder="e.g., Laplace transforms, poles, or leave blank"
              />
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="quiz-source"
                className="text-xs font-medium text-muted-foreground"
              >
                Source Document Scope
              </label>
              <select
                id="quiz-source"
                value={sourceFile}
                onChange={(e) => setSourceFile(e.target.value)}
                className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/20"
              >
                <option value="">All indexed documents ({files.length})</option>
                {files.map((f) => (
                  <option key={f.name} value={f.name}>
                    {f.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-1.5">
              <span className="text-xs font-medium text-muted-foreground">
                Number of Questions
              </span>
              <div className="grid grid-cols-4 gap-2">
                {QUESTION_COUNTS.map((count) => (
                  <button
                    key={count}
                    type="button"
                    aria-pressed={numQuestions === count}
                    onClick={() => setNumQuestions(count)}
                    className={cn(
                      "rounded-lg border py-2 font-mono text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      numQuestions === count
                        ? "border-primary bg-primary text-primary-foreground"
                        : "bg-background/60 text-muted-foreground hover:text-foreground"
                    )}
                  >
                    {count}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="text-xs font-medium text-muted-foreground">
                Difficulty
              </span>
              <div className="grid grid-cols-3 gap-2">
                {DIFFICULTIES.map((item) => (
                  <button
                    key={item.value}
                    type="button"
                    aria-pressed={difficulty === item.value}
                    onClick={() => setDifficulty(item.value)}
                    className={cn(
                      "rounded-lg border px-2 py-1.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      difficulty === item.value
                        ? "border-primary bg-primary/15 text-foreground ring-1 ring-primary"
                        : "bg-background/60 text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <div className="text-xs font-semibold">{item.label}</div>
                    <div className="truncate text-[10px] opacity-80">
                      {item.hint}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              <AlertCircleIcon className="size-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {!hasVectors && status && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-400">
              No indexed documents yet. Upload and index your files via Documents
              before generating a quiz.
            </div>
          )}

          <div className="flex items-center justify-between gap-3">
            <span className="text-xs text-muted-foreground">
              {status
                ? `Ready · ${files.length} document${files.length === 1 ? "" : "s"} available`
                : "Checking documents..."}
            </span>
            <Button
              type="submit"
              disabled={generating || (status !== null && !hasVectors)}
            >
              {generating ? (
                <>
                  <Loader2Icon className="mr-2 size-4 animate-spin" />
                  Generating Quiz...
                </>
              ) : (
                <>
                  <SparklesIcon className="mr-2 size-4" />
                  Generate Quiz
                </>
              )}
            </Button>
          </div>
        </form>

        {stats && stats.total_quizzes > 0 && (
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-2xl border bg-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold">Topic Mastery</h3>
                <span className="text-xs text-muted-foreground">
                  Weakest first
                </span>
              </div>
              <div className="space-y-2.5">
                {stats.topic_mastery.slice(0, 8).map((topicStat) => (
                  <div key={topicStat.topic_tag} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="truncate font-medium">
                        {topicStat.topic_tag}
                      </span>
                      <span className="shrink-0 font-mono text-muted-foreground">
                        {topicStat.correct}/{topicStat.total} (
                        {topicStat.accuracy_pct}%)
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                      <div
                        className={cn(
                          "h-full rounded-full",
                          barColorClass(topicStat.accuracy_pct)
                        )}
                        style={{ width: `${topicStat.accuracy_pct}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border bg-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold">Recent Quizzes</h3>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 px-2 text-xs text-muted-foreground hover:text-destructive"
                  disabled={clearingStats}
                  onClick={() => void handleClearStats()}
                >
                  <Trash2Icon className="mr-1 size-3.5" />
                  Clear Stats
                </Button>
              </div>
              <div className="space-y-2">
                {stats.recent_attempts
                  .slice()
                  .reverse()
                  .slice(0, 6)
                  .map((attempt) => (
                    <div
                      key={attempt.attempt_id}
                      className="flex items-center justify-between gap-2 rounded-xl border bg-background/50 px-3 py-2 text-xs"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="truncate font-medium">
                          {attempt.title}
                        </div>
                        <div className="text-[11px] capitalize text-muted-foreground">
                          {attempt.difficulty} ·{" "}
                          {formatDuration(attempt.duration_seconds)}
                        </div>
                      </div>
                      <span
                        className={cn(
                          "shrink-0 rounded-full border px-2 py-0.5 font-mono text-[11px] font-semibold",
                          gradeBadgeClass(attempt.accuracy_pct)
                        )}
                      >
                        {attempt.score}/{attempt.total} ({attempt.accuracy_pct}
                        %)
                      </span>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
