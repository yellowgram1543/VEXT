'use client';

import React, { useState, useEffect, useCallback } from 'react';
import Link from 'next/link';
import {
  Timer, Send, CheckCircle2, XCircle,
  Loader2, Lightbulb, UserCheck,
  ArrowRight, BarChart, Smile, Meh, Frown,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import MatrixInput, { createEmptyMatrix, isMatrixFilled } from '@/components/ui/MatrixInput';
import ReorderableList from '@/components/ui/ReorderableList';
import dynamic from 'next/dynamic';
const Editor = dynamic(() => import('@monaco-editor/react'), {
  ssr: false,
  loading: () => (
    <div className="h-[200px] bg-[#1e1e1e] flex items-center justify-center text-gray-500 font-code text-xs">
      Loading Editor...
    </div>
  ),
});

import {
  type QuestionType,
  type PublicQuizQuestion,
  type AnswerValue,
  type QuizBreakdown,
  DEMO_QUESTIONS,
  dimensionLabel,
  PASS_MARK,
} from '@/lib/quiz-grading';
import { toPublicQuizQuestion } from '@/lib/public-chapter';

export type { QuestionType, QuizQuestion, PublicQuizQuestion } from '@/lib/quiz-grading';

const CHOICE_TYPES: ReadonlySet<QuestionType> = new Set([
  'mcq',
  'true-false',
  'debugging',
  'interpretation',
  'model-selection',
  'image-analysis',
]);

interface QuestionFeedback {
  correct: boolean;
  explanation: string;
  correctAnswer: string | number | string[] | number[] | Array<Array<number | string>>;
}

interface QuizServerResult {
  score: number;
  passed: boolean;
  breakdown: QuizBreakdown;
  chapterCompleted?: boolean;
}

interface QuizCellProps {
  topicId?: string;
  questions: PublicQuizQuestion[];
  title?: string;
  description?: string;
  hasApply?: boolean;
  nextChapter?: { title: string; slug: { current: string } };
  onReviewChapter?: () => void;
  onSubmitQuiz?: (answers: Record<string, AnswerValue>) => Promise<QuizServerResult | null>;
  onProceedToApply?: () => void;
  onComplete?: (
    score: number,
    breakdown: QuizBreakdown | undefined,
    answers: Record<string, AnswerValue>
  ) => void;
}

const PUBLIC_DEMO_QUESTIONS: PublicQuizQuestion[] = DEMO_QUESTIONS.map((q) =>
  toPublicQuizQuestion(q)
);

export default function QuizCell({
  topicId,
  questions,
  title = 'Mastery Check',
  description = 'Demonstrate your understanding across all 7 cognitive dimensions.',
  hasApply = true,
  nextChapter,
  onReviewChapter,
  onSubmitQuiz,
  onProceedToApply,
  onComplete,
}: QuizCellProps) {
  const [currentQuestionIndex, setCurrentQuestionIndex] = useState(0);
  const [selectedOption, setSelectedOption] = useState<number | number[] | null>(null);
  const [numericalAnswer, setNumericalAnswer] = useState<string>('');
  const [essayAnswer, setEssayAnswer] = useState<string>('');
  const [checkedPoints, setCheckedPoints] = useState<boolean[]>([]);
  const [orderById, setOrderById] = useState<Record<string, number[]>>({});
  const [multiById, setMultiById] = useState<Record<string, number[]>>({});
  const [matrixById, setMatrixById] = useState<Record<string, string[][]>>({});
  const [showChecklist, setShowChecklist] = useState(false);
  const [confidence, setConfidence] = useState<'low' | 'med' | 'high' | null>(null);

  const [isSubmitted, setIsSubmitted] = useState(false);
  const [answers, setAnswers] = useState<
    Record<string, { val: AnswerValue; confidence: string | null }>
  >({});
  const [feedbackById, setFeedbackById] = useState<Record<string, QuestionFeedback>>({});
  const [checkError, setCheckError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [quizFinished, setQuizFinished] = useState(false);
  const [serverResult, setServerResult] = useState<QuizServerResult | null>(null);
  const [attemptStats, setAttemptStats] = useState<{ attempts: number; bestScore: number | null }>({
    attempts: 0,
    bestScore: null,
  });

  const refreshAttemptStats = useCallback(async () => {
    if (!topicId) return;
    try {
      const res = await fetch(`/api/progress/${topicId}`);
      if (!res.ok) return;
      const data = (await res.json()) as { attempts?: number; bestScore?: number | null };
      setAttemptStats({
        attempts: typeof data.attempts === 'number' ? data.attempts : 0,
        bestScore: typeof data.bestScore === 'number' ? data.bestScore : null,
      });
    } catch {
      // Non-critical display stats
    }
  }, [topicId]);

  useEffect(() => {
    if (!topicId) return;
    let cancelled = false;
    fetch(`/api/progress/${topicId}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { attempts?: number; bestScore?: number | null } | null) => {
        if (cancelled || !data) return;
        setAttemptStats({
          attempts: typeof data.attempts === 'number' ? data.attempts : 0,
          bestScore: typeof data.bestScore === 'number' ? data.bestScore : null,
        });
      })
      .catch(() => {
        // Non-critical display stats
      });
    return () => {
      cancelled = true;
    };
  }, [topicId]);

  const isUsingDemoFallback = !questions || questions.length === 0;
  const activeQuestions = isUsingDemoFallback ? PUBLIC_DEMO_QUESTIONS : questions;
  const currentQuestion = activeQuestions[currentQuestionIndex];
  const currentFeedback = feedbackById[currentQuestion.id];

  const isChoiceQuestion = CHOICE_TYPES.has(currentQuestion.type);
  const isRubricQuestion =
    currentQuestion.type === 'interview' || currentQuestion.type === 'scenario';
  const currentOrderingItems = currentQuestion.items || currentQuestion.options || [];
  const currentOrder: number[] =
    orderById[currentQuestion.id] ??
    Array.from({ length: currentOrderingItems.length }, (_, i) => i);
  const currentMulti: number[] = multiById[currentQuestion.id] ?? [];
  const currentMatrix: string[][] =
    matrixById[currentQuestion.id] ??
    createEmptyMatrix(currentQuestion.rows ?? 2, currentQuestion.cols ?? 2);

  const getCurrentVal = (): AnswerValue => {
    if (currentQuestion.type === 'numerical') return numericalAnswer;
    if (isRubricQuestion) return checkedPoints;
    if (currentQuestion.type === 'ordering') return currentOrder;
    if (currentQuestion.type === 'multi-select') return currentMulti;
    if (currentQuestion.type === 'matrix') return currentMatrix;
    return selectedOption;
  };

  const resetQuestionInputs = () => {
    setSelectedOption(null);
    setNumericalAnswer('');
    setEssayAnswer('');
    setCheckedPoints([]);
    setShowChecklist(false);
    setIsSubmitted(false);
    setConfidence(null);
    setCheckError(null);
  };

  const resetQuiz = () => {
    setCurrentQuestionIndex(0);
    setAnswers({});
    setFeedbackById({});
    setOrderById({});
    setMultiById({});
    setMatrixById({});
    setServerResult(null);
    setQuizFinished(false);
    resetQuestionInputs();
  };

  const handleRevealChecklist = () => {
    if (essayAnswer.trim().length < 20) return;
    setShowChecklist(true);
  };

  const handleSubmit = async () => {
    const val = getCurrentVal();
    setLoading(true);
    setCheckError(null);

    try {
      if (topicId) {
        const res = await fetch('/api/check-answer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            chapterId: topicId,
            kind: 'quiz',
            questionId: currentQuestion.id,
            value: val,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          setCheckError(data.error || 'Could not check answer right now.');
          return;
        }
        setFeedbackById((prev) => ({
          ...prev,
          [currentQuestion.id]: {
            correct: Boolean(data.correct),
            explanation: String(data.explanation ?? ''),
            correctAnswer: data.correctAnswer,
          },
        }));
      }

      setAnswers((prev) => ({
        ...prev,
        [currentQuestion.id]: { val, confidence },
      }));
      setIsSubmitted(true);
    } catch {
      setCheckError('Network error while checking answer.');
    } finally {
      setLoading(false);
    }
  };

  const buildFallbackSummary = (
    allFeedback: Record<string, QuestionFeedback>
  ): QuizServerResult => {
    const breakdown: QuizBreakdown = {};
    let correctCount = 0;
    for (const q of activeQuestions) {
      const label = dimensionLabel(q);
      if (!breakdown[label]) breakdown[label] = { total: 0, correct: 0 };
      breakdown[label].total += 1;
      if (allFeedback[q.id]?.correct) {
        correctCount += 1;
        breakdown[label].correct += 1;
      }
    }
    const score = activeQuestions.length > 0 ? correctCount / activeQuestions.length : 0;
    return { score, passed: score >= PASS_MARK, breakdown };
  };

  const handleNext = async () => {
    if (currentQuestionIndex < activeQuestions.length - 1) {
      setCurrentQuestionIndex(currentQuestionIndex + 1);
      resetQuestionInputs();
      return;
    }

    setLoading(true);
    setCheckError(null);
    const allAnswers = {
      ...answers,
      [currentQuestion.id]: { val: getCurrentVal(), confidence },
    };
    setAnswers(allAnswers);

    const rawAnswers: Record<string, AnswerValue> = Object.fromEntries(
      Object.entries(allAnswers).map(([id, entry]) => [id, entry.val])
    );

    try {
      let graded: QuizServerResult | null = null;
      if (onSubmitQuiz) {
        graded = await onSubmitQuiz(rawAnswers);
      }
      const summary = graded ?? buildFallbackSummary(feedbackById);
      setServerResult(summary);
      setQuizFinished(true);
      await refreshAttemptStats();
    } finally {
      setLoading(false);
    }
  };

  const canSubmit = () => {
    if (loading) return false;
    if (isChoiceQuestion) return selectedOption !== null;
    if (currentQuestion.type === 'numerical') return numericalAnswer.trim().length > 0;
    if (isRubricQuestion) return showChecklist;
    if (currentQuestion.type === 'ordering') {
      return currentOrder.length === currentOrderingItems.length && currentOrderingItems.length > 0;
    }
    if (currentQuestion.type === 'multi-select') {
      return currentMulti.length > 0;
    }
    if (currentQuestion.type === 'matrix') {
      return isMatrixFilled(currentMatrix);
    }
    return false;
  };

  if (quizFinished && serverResult) {
    const { score: finalScore, passed, breakdown: dimensionBreakdown } = serverResult;
    const rawAnswers: Record<string, AnswerValue> = Object.fromEntries(
      Object.entries(answers).map(([id, entry]) => [id, entry.val])
    );

    return (
      <div className="flex flex-col gap-8">
        <div className="bg-white flex flex-col items-center gap-8 p-12 text-center border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_] animate-in zoom-in-95 duration-500">
          <div
            className={cn(
              'w-24 h-24 rounded-full border-4 border-brand-dark flex items-center justify-center shadow-[4px_4px_0px_0px_#330C2F]',
              passed ? 'bg-green-400' : 'bg-red-400'
            )}
          >
            {passed ? (
              <CheckCircle2 className="w-12 h-12 text-brand-dark" />
            ) : (
              <XCircle className="w-12 h-12 text-brand-dark" />
            )}
          </div>

          <div className="space-y-2">
            <h2 className="text-4xl sm:text-5xl font-black text-brand-dark uppercase tracking-tighter">
              {passed
                ? hasApply
                  ? 'Mastery Achieved!'
                  : 'Chapter complete ✓'
                : 'Mastery Failed'}
            </h2>
            <div className="text-brand-dark/40 font-black uppercase tracking-[0.3em] text-xs">
              Score: {Math.round(finalScore * 100)}% | Goal: 80%+
              {attemptStats.attempts > 0 && (
                <>
                  {' '}
                  | Attempts: {attemptStats.attempts} | Best:{' '}
                  {Math.round((attemptStats.bestScore ?? finalScore) * 100)}%
                </>
              )}
            </div>
          </div>

          <div className="w-full max-w-lg space-y-6 bg-slate-50 p-8 rounded-neo border-3 border-brand-dark shadow-[4px_4px_0px_0px_]">
            <h3 className="text-xs font-black uppercase tracking-widest text-brand-dark/60 flex items-center gap-2 justify-center">
              <BarChart className="w-4 h-4" /> Dimension Breakdown
            </h3>
            <div className="space-y-4">
              {Object.entries(dimensionBreakdown).map(([dim, stats], idx) => {
                const perc = stats.total > 0 ? (stats.correct / stats.total) * 100 : 0;
                return (
                  <div
                    key={dim}
                    className="space-y-2 animate-in slide-in-from-left duration-500"
                    style={{ animationDelay: `${idx * 150}ms` } as React.CSSProperties}
                  >
                    <div className="flex justify-between text-xs font-black uppercase tracking-wider text-brand-dark/70">
                      <span>{dim}</span>
                      <span>
                        {stats.correct} / {stats.total}
                      </span>
                    </div>
                    <div className="h-3 bg-white border-2 border-brand-dark rounded-full overflow-hidden">
                      <div
                        className={cn(
                          'h-full transition-all duration-1000',
                          perc >= 80 ? 'bg-green-400' : perc >= 50 ? 'bg-yellow-400' : 'bg-red-400'
                        )}
                        style={{ width: `${perc}%` } as React.CSSProperties}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="flex flex-wrap justify-center gap-4">
            {!passed && (
              <button
                onClick={resetQuiz}
                className="bg-white text-brand-dark border-3 border-brand-dark px-10 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all"
              >
                Try Again
              </button>
            )}
            {passed && hasApply && (
              <button
                onClick={() => {
                  if (onProceedToApply) {
                    onProceedToApply();
                  } else {
                    onComplete?.(finalScore, dimensionBreakdown, rawAnswers);
                  }
                }}
                title="Proceed to Apply Stage"
                className="bg-[#7B287D] text-white border-3 border-brand-dark px-10 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-2"
              >
                Proceed to Apply <ArrowRight className="w-5 h-5" />
              </button>
            )}
            {passed && !hasApply && (
              <>
                {nextChapter ? (
                  <Link
                    href={`/chapters/${nextChapter.slug.current}`}
                    className="bg-[#7B287D] text-white border-3 border-brand-dark px-10 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-2"
                  >
                    Next chapter <ArrowRight className="w-5 h-5" />
                  </Link>
                ) : (
                  <Link
                    href="/"
                    className="bg-[#7B287D] text-white border-3 border-brand-dark px-10 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-2"
                  >
                    Back to dashboard <ArrowRight className="w-5 h-5" />
                  </Link>
                )}
                {onReviewChapter && (
                  <button
                    type="button"
                    onClick={onReviewChapter}
                    className="bg-white text-brand-dark border-3 border-brand-dark px-8 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all"
                  >
                    Review this chapter
                  </button>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    );
  }

  const rubricPoints = currentQuestion.rubric || [];

  return (
    <div className="flex flex-col gap-8">
      {isUsingDemoFallback && process.env.NODE_ENV !== 'production' && (
        <div
          role="status"
          className="bg-yellow-50 border-3 border-yellow-600 rounded-neo p-4 text-xs font-black uppercase tracking-wider text-yellow-900 shadow-[4px_4px_0px_0px_#a16207]"
        >
          Dev warning: this chapter has no quiz questions — showing demo fallback questions.
        </div>
      )}
      <div className="bg-white flex flex-col gap-8">
        <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-6 border-b-3 border-brand-dark pb-6">
          <div className="space-y-1">
            <h2 className="text-3xl font-black text-brand-dark uppercase tracking-tighter leading-none">
              {title}
            </h2>
            <p className="text-sm text-brand-dark/50 font-bold uppercase tracking-widest">
              {description}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            {attemptStats.attempts > 0 && (
              <div className="bg-slate-50 border-3 border-brand-dark text-brand-dark px-4 py-3 rounded-neo text-xs font-black uppercase tracking-widest shadow-[4px_4px_0px_0px_#330C2F]">
                Attempts: {attemptStats.attempts} | Best:{' '}
                {Math.round((attemptStats.bestScore ?? 0) * 100)}%
              </div>
            )}
            <div className="flex items-center gap-3 bg-white border-3 border-brand-dark text-brand-dark px-6 py-3 rounded-neo text-xs font-black uppercase tracking-widest shadow-[4px_4px_0px_0px_#330C2F]">
              <Timer className="w-4 h-4 text-[#7B287D]" />
              <span>
                Question {currentQuestionIndex + 1} / {activeQuestions.length}
              </span>
            </div>
          </div>
        </div>

        <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
          <div className="flex items-start gap-5">
            <div className="flex items-center justify-center w-12 h-12 border-3 border-brand-dark rounded-neo font-heading font-black text-xl bg-[#CDB4DB] shrink-0 shadow-[4px_4px_0px_0px_#330C2F]">
              {currentQuestionIndex + 1}
            </div>
            <div className="flex flex-col gap-3 mt-1">
              <div className="flex items-center gap-2 px-3 py-1.5 bg-brand-dark/5 border-2 border-brand-dark/10 rounded-full w-fit text-xs font-black uppercase tracking-widest text-brand-dark/60">
                {currentQuestion.type.charAt(0).toUpperCase() +
                  currentQuestion.type.slice(1).replace('-', ' ')}
              </div>
              <h4 className="text-2xl font-black text-brand-dark leading-tight max-w-3xl">
                <RichText text={currentQuestion.question} />
              </h4>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 pl-16">
            {currentQuestion.image && (
              <div className="mb-6 border-3 border-brand-dark rounded-neo overflow-hidden bg-slate-50 shadow-[4px_4px_0px_0px_]">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={currentQuestion.image}
                  alt={currentQuestion.question}
                  className="w-full h-auto object-contain max-h-[300px]"
                />
                <div className="p-2 bg-brand-dark text-white text-xs font-black uppercase tracking-widest text-center">
                  Visual Evidence Reference
                </div>
              </div>
            )}

            {currentQuestion.code && (
              <div className="mb-6 border-3 border-brand-dark rounded-neo overflow-hidden bg-[#1E1E2F] shadow-[4px_4px_0px_0px_] h-[200px]">
                <Editor
                  height="100%"
                  language="python"
                  theme="vs-dark"
                  value={currentQuestion.code}
                  options={{ readOnly: true, minimap: { enabled: false }, fontSize: 12 }}
                />
              </div>
            )}

            {currentQuestion.type === 'ordering' && (
              <div className="space-y-4">
                <ReorderableList
                  items={currentOrderingItems}
                  order={currentOrder}
                  disabled={isSubmitted || loading}
                  onChange={(nextOrder) =>
                    setOrderById((prev) => ({ ...prev, [currentQuestion.id]: nextOrder }))
                  }
                  positionStatus={
                    isSubmitted &&
                    currentFeedback &&
                    Array.isArray(currentFeedback.correctAnswer)
                      ? Object.fromEntries(
                          currentOrder.map((itemIdx, pos) => [
                            pos,
                            itemIdx === (currentFeedback.correctAnswer as number[])[pos],
                          ])
                        )
                      : undefined
                  }
                />
              </div>
            )}

            {currentQuestion.type === 'multi-select' && (
              <div className="space-y-4">
                <p className="text-xs font-black uppercase tracking-widest text-brand-dark/50">
                  Select all that apply
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4" role="group" aria-label="Select all that apply">
                  {currentQuestion.options?.map((option, index) => {
                    const isChecked = currentMulti.includes(index);
                    const expectedArr =
                      isSubmitted &&
                      currentFeedback &&
                      Array.isArray(currentFeedback.correctAnswer)
                        ? (currentFeedback.correctAnswer as number[])
                        : [];
                    const isExpectedCorrect = isSubmitted && expectedArr.includes(index);

                    return (
                      <button
                        key={index}
                        type="button"
                        disabled={isSubmitted || loading}
                        aria-pressed={isChecked}
                        onClick={() =>
                          setMultiById((prev) => {
                            const cur = prev[currentQuestion.id] ?? [];
                            const next = cur.includes(index)
                              ? cur.filter((i) => i !== index)
                              : [...cur, index].sort((a, b) => a - b);
                            return { ...prev, [currentQuestion.id]: next };
                          })
                        }
                        className={cn(
                          'p-5 text-left border-3 border-brand-dark rounded-neo font-black transition-all shadow-[4px_4px_0px_0px_] flex items-center gap-3',
                          isSubmitted
                            ? isChecked && isExpectedCorrect
                              ? 'bg-green-300 text-brand-dark'
                              : isChecked && !isExpectedCorrect
                                ? 'bg-red-300 text-brand-dark'
                                : !isChecked && isExpectedCorrect
                                  ? 'bg-green-100 border-green-700 border-dashed text-green-950'
                                  : 'bg-white text-brand-dark/60'
                            : isChecked
                              ? 'bg-[#7B287D] text-white'
                              : 'bg-white text-brand-dark hover:bg-surface-container'
                        )}
                      >
                        <span
                          className={cn(
                            'w-6 h-6 rounded border-2 flex items-center justify-center text-xs font-black shrink-0',
                            isChecked
                              ? 'bg-white text-[#7B287D] border-white'
                              : 'border-brand-dark/40 text-transparent'
                          )}
                        >
                          ✓
                        </span>
                        <span className="min-w-0">
                          <RichText text={option} />
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {currentQuestion.type === 'matrix' && (
              <div className="space-y-4">
                <p className="text-xs font-black uppercase tracking-widest text-brand-dark/50">
                  Enter each matrix entry (decimals or fractions like 1/2)
                </p>
                <MatrixInput
                  rows={currentQuestion.rows ?? 2}
                  cols={currentQuestion.cols ?? 2}
                  value={currentMatrix}
                  disabled={isSubmitted || loading}
                  onChange={(nextGrid) =>
                    setMatrixById((prev) => ({ ...prev, [currentQuestion.id]: nextGrid }))
                  }
                  ariaLabelPrefix={`Quiz matrix ${currentQuestion.id}`}
                />
                {currentQuestion.hint && !isSubmitted && (
                  <div className="flex items-center gap-3 p-4 bg-yellow-50 border-2 border-yellow-200 rounded-neo-sm">
                    <div className="p-2 bg-yellow-200 rounded-lg">
                      <Lightbulb className="w-4 h-4 text-yellow-700" />
                    </div>
                    <div className="text-sm font-bold text-yellow-800">
                      <RichText text={currentQuestion.hint} />
                    </div>
                  </div>
                )}
              </div>
            )}

            {isChoiceQuestion && (
              <div className="space-y-8">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {currentQuestion.options?.map((option, index) => {
                    const isSelected = selectedOption === index;
                    const isRevealedCorrect =
                      isSubmitted &&
                      currentFeedback &&
                      currentFeedback.correctAnswer === index;

                    return (
                      <button
                        key={index}
                        disabled={isSubmitted || loading}
                        onClick={() => setSelectedOption(index)}
                        title={`Option ${index + 1}: ${option}`}
                        className={cn(
                          'p-6 text-left border-3 border-brand-dark rounded-neo font-black transition-all shadow-[4px_4px_0px_0px_] active:translate-x-1 active:translate-y-1 active:shadow-none group',
                          isSelected
                            ? isSubmitted
                              ? currentFeedback?.correct
                                ? 'bg-green-400 text-brand-dark'
                                : 'bg-red-400 text-brand-dark'
                              : 'bg-[#7B287D] text-white'
                            : isRevealedCorrect
                              ? 'bg-green-100 border-green-600 text-green-900 border-dashed'
                              : 'bg-white text-brand-dark hover:bg-surface-container'
                        )}
                      >
                        <RichText text={option} />
                      </button>
                    );
                  })}
                </div>

                {selectedOption !== null && !isSubmitted && (
                  <div className="animate-in slide-in-from-top-4 duration-300 space-y-4">
                    <p className="text-xs font-black uppercase tracking-[0.2em] text-brand-dark/40 text-center">
                      Confidence Level (optional)
                    </p>
                    <div className="flex justify-center gap-3">
                      {[
                        { id: 'low', icon: Frown, label: 'Uncertain' },
                        { id: 'med', icon: Meh, label: 'Fair' },
                        { id: 'high', icon: Smile, label: 'Confident' },
                      ].map((level) => (
                        <button
                          key={level.id}
                          title={level.label}
                          onClick={() => setConfidence(level.id as 'low' | 'med' | 'high')}
                          className={cn(
                            'flex items-center gap-2 px-6 py-3 rounded-neo border-3 border-brand-dark text-xs font-black uppercase tracking-widest transition-all',
                            confidence === level.id
                              ? 'bg-[#7B287D] text-white shadow-[4px_4px_0px_0px_#330C2F] translate-y-[-2px]'
                              : 'bg-white text-brand-dark/60 hover:text-brand-dark'
                          )}
                        >
                          <level.icon className="w-4 h-4" />
                          {level.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {currentQuestion.type === 'numerical' && (
              <div className="space-y-4">
                <input
                  type="text"
                  value={numericalAnswer}
                  onChange={(e) => setNumericalAnswer(e.target.value)}
                  disabled={isSubmitted || loading}
                  placeholder="Type your calculated value..."
                  title="Numerical Answer Input"
                  className="w-full p-6 text-2xl font-black border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_] focus:outline-none focus:translate-x-1 focus:translate-y-1 focus:shadow-none transition-all placeholder:text-brand-dark/20"
                />
                {currentQuestion.hint && !isSubmitted && (
                  <div className="flex items-center gap-3 p-4 bg-yellow-50 border-2 border-yellow-200 rounded-neo-sm">
                    <div className="p-2 bg-yellow-200 rounded-lg">
                      <Lightbulb className="w-4 h-4 text-yellow-700" />
                    </div>
                    <div className="text-sm font-bold text-yellow-800">
                      <span className="uppercase text-xs font-black opacity-50 block tracking-widest">
                        Pro-tip
                      </span>
                      <RichText text={currentQuestion.hint} />
                    </div>
                  </div>
                )}
              </div>
            )}

            {isRubricQuestion && (
              <div className="space-y-6">
                <div className="space-y-2">
                  <label
                    htmlFor="essay-answer"
                    className="text-xs font-black uppercase tracking-widest text-brand-dark/40"
                  >
                    Your Explanation
                  </label>
                  <textarea
                    id="essay-answer"
                    value={essayAnswer}
                    onChange={(e) => setEssayAnswer(e.target.value)}
                    disabled={isSubmitted || showChecklist}
                    placeholder="Explain your reasoning (at least 20 characters)..."
                    className="w-full p-6 h-40 text-lg font-bold border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_] focus:outline-none focus:translate-x-1 focus:translate-y-1 focus:shadow-none transition-all bg-slate-50"
                  />
                </div>

                {!showChecklist && !isSubmitted && (
                  <button
                    onClick={handleRevealChecklist}
                    disabled={essayAnswer.trim().length < 20}
                    className="w-full py-4 bg-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all flex items-center justify-center gap-3 disabled:opacity-30"
                  >
                    <Send className="w-4 h-4" />
                    <span>Finalize Answer &amp; Self-Check</span>
                  </button>
                )}

                {showChecklist && (
                  <div className="animate-in slide-in-from-top-4 duration-300">
                    <div className="bg-[#7B287D] text-white p-4 rounded-t-neo border-x-3 border-t-3 border-brand-dark">
                      <h5 className="text-xs font-black uppercase tracking-widest flex items-center gap-2">
                        <UserCheck className="w-4 h-4" /> Self-Evaluation Checklist
                      </h5>
                    </div>
                    <div className="border-3 border-brand-dark p-6 space-y-4 rounded-b-neo bg-white shadow-[4px_4px_0px_0px_]">
                      {rubricPoints.map((point, idx) => (
                        <label key={idx} className="flex items-center gap-4 cursor-pointer group">
                          <input
                            type="checkbox"
                            checked={checkedPoints[idx] || false}
                            disabled={isSubmitted}
                            onChange={(e) => {
                              const newPoints = rubricPoints.map((_, i) =>
                                i === idx ? e.target.checked : Boolean(checkedPoints[i])
                              );
                              setCheckedPoints(newPoints);
                            }}
                            className="w-6 h-6 border-3 border-brand-dark rounded-md checked:bg-green-400 transition-all cursor-pointer"
                          />
                          <span className="font-bold text-sm text-brand-dark/80 group-hover:text-brand-dark">
                            <RichText text={point} />
                          </span>
                        </label>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {checkError && (
          <div className="ml-16 p-4 bg-red-50 border-3 border-red-600 rounded-neo text-xs font-bold text-red-900">
            {checkError}
          </div>
        )}

        {isSubmitted && currentFeedback && (
          <div
            className={cn(
              'ml-16 p-8 border-3 rounded-neo animate-in fade-in slide-in-from-top-4 shadow-[4px_4px_0px_0px_]',
              currentFeedback.correct
                ? 'bg-green-50 border-green-800'
                : 'bg-red-50 border-red-800'
            )}
          >
            <div className="flex items-center gap-3 mb-3">
              {currentFeedback.correct ? (
                <CheckCircle2 className="w-6 h-6 text-green-700" />
              ) : (
                <XCircle className="w-6 h-6 text-red-700" />
              )}
              <span className="font-black uppercase tracking-widest text-sm text-brand-dark">
                {currentFeedback.correct ? 'Correct — Coaching Insight' : 'Not Quite — Coaching Insight'}
              </span>
            </div>
            <div className="font-bold text-brand-dark/80 leading-relaxed border-t-2 border-brand-dark/10 pt-4">
              <RichText text={currentFeedback.explanation} />
            </div>
          </div>
        )}

        <div className="flex justify-end gap-6 pt-8 border-t-3 border-brand-dark border-dashed mt-8">
          {!isSubmitted ? (
            <button
              disabled={!canSubmit()}
              onClick={handleSubmit}
              className="bg-[#7B287D] text-white border-3 border-brand-dark px-12 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all disabled:opacity-30 disabled:cursor-not-allowed flex items-center gap-2"
            >
              {loading && <Loader2 className="w-4 h-4 animate-spin" />}
              Submit Verdict
            </button>
          ) : (
            <button
              onClick={handleNext}
              disabled={loading}
              className="bg-white text-brand-dark border-3 border-brand-dark px-12 py-4 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-2"
            >
              {loading && <Loader2 className="w-4 h-4 animate-spin" />}
              {currentQuestionIndex < activeQuestions.length - 1
                ? 'Next Challenge'
                : 'Complete Assessment'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
