'use client';

import React, { useState } from 'react';
import {
  CheckCircle,
  XCircle,
  Loader2,
  RefreshCw,
  ArrowRight,
  Calculator,
  Lightbulb,
  FileCode,
  Play,
  Terminal,
  Eye,
  HelpCircle,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import dynamic from 'next/dynamic';
const Editor = dynamic(() => import('@monaco-editor/react'), {
  ssr: false,
  loading: () => (
    <div className="h-[200px] bg-[#1e1e1e] flex items-center justify-center text-gray-500 font-code text-xs">
      Loading Editor...
    </div>
  ),
});
import RichText from '@/components/RichText';
import MatrixInput, { createEmptyMatrix, isMatrixFilled } from '@/components/ui/MatrixInput';
import ExpressionInput from '@/components/ui/ExpressionInput';
import { usePyodide } from '@/hooks/usePyodide';
import { cn } from '@/lib/utils';

type TabType = 'coding' | 'math' | 'concept';

export interface PracticeExercise {
  id: string;
  tab: TabType;
  type: string;
  label: string;
  instruction: string;
  iconName?: string;
  hints?: string[];
  initialCode?: string;
  options?: string[];
  rows?: number;
  cols?: number;
  variables?: string[];
}

interface PracticeCellProps {
  topicId: string;
  onComplete?: () => void;
  status?: 'COMPLETED' | 'ACTIVE' | 'LOCKED';
  loading?: boolean;
  exercises?: PracticeExercise[];
  initialSolvedIds?: string[];
}

interface CheckFeedback {
  correct: boolean;
  parseError?: boolean;
  explanation?: string;
  correctAnswer?: string | number;
}

const ProgressiveHint = ({
  hints,
}: {
  hints: string[];
}) => {
  const [hintLevel, setHintLevel] = useState(0);

  if (hints.length === 0) return null;

  return (
    <div className="mt-4 space-y-3">
      <div className="flex flex-wrap gap-2">
        {hints.map((_, idx) => (
          <button
            key={idx}
            onClick={() => setHintLevel(idx + 1)}
            className={cn(
              'min-h-[36px] flex items-center gap-1.5 px-3 py-1.5 rounded-full border-2 font-black text-xs uppercase tracking-[0.12em] transition-all',
              hintLevel > idx
                ? 'bg-yellow-100 border-yellow-600 text-yellow-800'
                : 'bg-white border-brand-dark/20 text-brand-dark/60 hover:border-brand-dark/40'
            )}
          >
            <Lightbulb className="w-3 h-3" />
            Hint {idx + 1}
          </button>
        ))}
      </div>

      {hintLevel > 0 && (
        <div className="space-y-2">
          {Array.from({ length: hintLevel }).map((_, idx) => (
            <div
              key={idx}
              className="p-3 bg-yellow-50 border-2 border-yellow-200 rounded-neo-sm flex items-start gap-3 animate-in slide-in-from-left-2 duration-200"
            >
              <HelpCircle className="w-4 h-4 text-yellow-600 shrink-0 mt-0.5" />
              <div className="text-xs font-medium text-yellow-900 italic">
                <RichText text={hints[idx]} />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export default function PracticeCell({
  topicId,
  onComplete,
  status,
  loading: externalLoading,
  exercises: providedExercises,
  initialSolvedIds = [],
}: PracticeCellProps) {
  const currentExercises = providedExercises || [];

  const [activeTab, setActiveTab] = useState<TabType>(() => {
    if (currentExercises.some((ex) => ex.tab === 'coding')) return 'coding';
    if (currentExercises.some((ex) => ex.tab === 'math')) return 'math';
    if (currentExercises.some((ex) => ex.tab === 'concept')) return 'concept';
    return 'coding';
  });

  const [answers, setAnswers] = useState<Record<string, string>>(() => {
    const initial: Record<string, string> = {};
    currentExercises.forEach((ex) => {
      if (ex.initialCode) initial[ex.id] = ex.initialCode;
    });
    return initial;
  });

  const [solvedIds, setSolvedIds] = useState<Set<string>>(() => new Set(initialSolvedIds));
  const [matrixAnswers, setMatrixAnswers] = useState<Record<string, string[][]>>({});
  const [conceptChoices, setConceptChoices] = useState<Record<string, number>>({});
  const [feedbackById, setFeedbackById] = useState<Record<string, CheckFeedback>>({});
  const [checkingId, setCheckingId] = useState<string | null>(null);
  const [solutions, setSolutions] = useState<Record<string, { text?: string; error?: string }>>({});
  const [loadingSolutionId, setLoadingSolutionId] = useState<string | null>(null);

  const [outputs, setOutputs] = useState<
    Record<string, { stdout: string; stderr: string; testsPassed?: boolean; testError?: string }>
  >({});
  const [executingId, setExecutingId] = useState<string | null>(null);
  const [isDone, setIsDone] = useState(false);
  const isCompleted = status === 'COMPLETED';

  const {
    runCode,
    resetKernel,
    isLoading: pyodideLoading,
    loadingMessage: pyodideLoadingMessage,
    error: pyodideError,
  } = usePyodide();

  const markSolved = (id: string) => {
    setSolvedIds((prev) => {
      const next = new Set(prev);
      next.add(id);
      return next;
    });
  };

  const allSolved =
    currentExercises.length === 0 || currentExercises.every((ex) => solvedIds.has(ex.id));
  const solvedCount = currentExercises.filter((ex) => solvedIds.has(ex.id)).length;

  const handleInputChange = (id: string, value: string) => {
    setAnswers((prev) => ({ ...prev, [id]: value }));
  };

  const handleCheckAnswer = async (
    ex: PracticeExercise,
    kind: 'practice-math' | 'practice-concept',
    value: string | number | string[][]
  ) => {
    setCheckingId(ex.id);
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId: topicId,
          kind,
          questionId: ex.id,
          value,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFeedbackById((prev) => ({
          ...prev,
          [ex.id]: { correct: false, explanation: data.error || 'Could not check answer.' },
        }));
        return;
      }
      const isCorrect = Boolean(data.correct);
      const isParseError = Boolean(data.parseError);
      if (isCorrect) markSolved(ex.id);
      setFeedbackById((prev) => ({
        ...prev,
        [ex.id]: {
          correct: isCorrect,
          parseError: isParseError,
          explanation: data.explanation,
          correctAnswer: data.correctAnswer,
        },
      }));
    } catch {
      setFeedbackById((prev) => ({
        ...prev,
        [ex.id]: { correct: false, explanation: 'Network error while checking answer.' },
      }));
    } finally {
      setCheckingId(null);
    }
  };

  const handleFetchSolution = async (questionId: string) => {
    setLoadingSolutionId(questionId);
    try {
      const params = new URLSearchParams({ chapterId: topicId, questionId });
      const res = await fetch(`/api/solution?${params.toString()}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setSolutions((prev) => ({
          ...prev,
          [questionId]: { error: data.error || 'Solution is locked until you run the exercise.' },
        }));
        return;
      }
      setSolutions((prev) => ({
        ...prev,
        [questionId]: { text: String(data.solution ?? '') },
      }));
    } catch {
      setSolutions((prev) => ({
        ...prev,
        [questionId]: { error: 'Network error while fetching solution.' },
      }));
    } finally {
      setLoadingSolutionId(null);
    }
  };

  const handleRunCode = async (id: string) => {
    const code = answers[id];
    if (!code) return;

    setExecutingId(id);
    try {
      await resetKernel();
      const userResult = await runCode(code);
      let passed = false;
      let testError = '';
      let combinedStdout = userResult.stdout;
      let combinedStderr = userResult.stderr;

      if (!userResult.stderr) {
        const testsRes = await fetch('/api/practice/code-tests', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ chapterId: topicId, questionId: id }),
        });
        const testsData = await testsRes.json().catch(() => ({}));
        const testSource = typeof testsData.tests === 'string' ? testsData.tests.trim() : '';

        if (testSource.length > 0) {
          const testRun = await runCode(testSource);
          if (testRun.stdout) {
            combinedStdout = combinedStdout
              ? `${combinedStdout}\n${testRun.stdout}`
              : testRun.stdout;
          }
          if (testRun.stderr) {
            passed = false;
            testError = testRun.stderr;
            combinedStderr = testRun.stderr;
          } else {
            passed = true;
          }
        } else {
          passed = true;
        }
      } else {
        testError = userResult.stderr;
      }

      setOutputs((prev) => ({
        ...prev,
        [id]: {
          stdout: combinedStdout,
          stderr: combinedStderr,
          testsPassed: passed,
          testError: testError || undefined,
        },
      }));

      await fetch('/api/practice/code-result', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId: topicId,
          questionId: id,
          passed,
          stdout: combinedStdout,
          code,
        }),
      });

      if (passed) markSolved(id);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setOutputs((prev) => ({
        ...prev,
        [id]: { stdout: '', stderr: msg, testsPassed: false, testError: msg },
      }));
    } finally {
      setExecutingId(null);
    }
  };

  const resetToStarter = (id: string) => {
    const original = currentExercises.find((ex) => ex.id === id)?.initialCode;
    if (original) {
      setAnswers((prev) => ({ ...prev, [id]: original }));
      setOutputs((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
    }
  };

  const activeExercises = currentExercises.filter((ex) => ex.tab === activeTab);

  if (currentExercises.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-12 text-center gap-6 bg-slate-50 border-3 border-dashed border-brand-dark/10 rounded-neo">
        <div className="p-4 bg-white rounded-full border-2 border-brand-dark/10">
          <Sparkles className="w-8 h-8 text-[#7B287D]" />
        </div>
        <div className="space-y-2">
          <h3 className="font-heading font-black uppercase text-xl">Practice Complete</h3>
          <p className="text-brand-dark/60 font-medium max-w-xs">
            You&apos;ve mastered the concepts. Ready to test your knowledge?
          </p>
        </div>
        <button
          onClick={onComplete}
          disabled={externalLoading || isCompleted}
          className="px-8 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-2"
        >
          Proceed to Quiz <ArrowRight className="w-4 h-4" />
        </button>
      </div>
    );
  }

  if (isDone) {
    return (
      <div className="space-y-8 bg-white">
        <div className="bg-white border-4 border-brand-dark rounded-neo p-8 shadow-[4px_4px_0px_0px_] animate-in zoom-in-95 duration-200">
          <div className="flex flex-col items-center text-center gap-6">
            <div className="w-20 h-20 bg-green-400 rounded-full border-4 border-brand-dark flex items-center justify-center shadow-[4px_4px_0px_0px_#14532d]">
              <CheckCircle className="w-10 h-10 text-white" />
            </div>
            <div>
              <h2 className="text-3xl font-black uppercase tracking-tight mb-2">
                Practice Session Finished
              </h2>
              <p className="text-brand-dark/60 font-medium max-w-md">
                You&apos;ve completed the coding, math, and conceptual exercises. Your foundation is
                solid!
              </p>
            </div>
            <div className="flex flex-wrap justify-center gap-4 w-full pt-4">
              <button
                onClick={() => setIsDone(false)}
                className="px-8 py-3 bg-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all"
              >
                Review Tasks
              </button>
              <button
                onClick={onComplete}
                disabled={externalLoading || isCompleted}
                className="px-8 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-2 disabled:opacity-50"
              >
                {externalLoading ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <ArrowRight className="w-4 h-4" />
                )}
                Go to Quiz
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const getIcon = (iconName?: string) => {
    switch (iconName?.toLowerCase()) {
      case 'calculator':
        return Calculator;
      case 'code':
        return FileCode;
      default:
        return HelpCircle;
    }
  };

  return (
    <div className="w-full flex flex-col gap-8">
      {/* Tab Selection: equal-width tabs with solved count */}
      <div className="grid grid-cols-3 gap-2 p-1.5 bg-slate-50 border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F]">
        {(['coding', 'math', 'concept'] as TabType[]).map((tab) => {
          const tabExercises = currentExercises.filter((ex) => ex.tab === tab);
          const tabSolved = tabExercises.filter((ex) => solvedIds.has(ex.id)).length;
          const label = tab.charAt(0).toUpperCase() + tab.slice(1);
          return (
            <button
              key={tab}
              type="button"
              onClick={() => setActiveTab(tab)}
              className={cn(
                'min-h-[44px] px-3 py-2 rounded-neo border-2 border-brand-dark font-heading font-black text-xs transition-all flex items-center justify-center gap-1.5',
                activeTab === tab
                  ? 'bg-[#7B287D] text-white shadow-[2px_2px_0px_0px_#330C2F]'
                  : 'bg-white text-brand-dark hover:bg-white/80'
              )}
            >
              <span>{label}</span>
              <span className={cn('font-mono text-xs', activeTab === tab ? 'text-white/85' : 'text-brand-dark/60')}>
                {tabSolved}/{tabExercises.length}
              </span>
            </button>
          );
        })}
      </div>

      {/* Exercise Cards Stack */}
      <div className="grid grid-cols-1 gap-8">
        {activeExercises.map((ex) => {
          const output = outputs[ex.id];
          const isExecuting = executingId === ex.id;
          const isChecking = checkingId === ex.id;
          const feedback = feedbackById[ex.id];
          const solutionState = solutions[ex.id];
          const Icon = getIcon(ex.iconName);

          return (
            <div
              key={ex.id}
              className="border-3 border-brand-dark rounded-neo p-4 sm:p-6 bg-white shadow-[4px_4px_0px_0px_#330C2F] animate-in fade-in slide-in-from-bottom-2 duration-300"
            >
              <div className="flex items-start justify-between gap-3 mb-4">
                <div className="flex items-center gap-3 min-w-0">
                  <div className="p-2 bg-brand-dark/5 rounded-lg shrink-0">
                    <Icon className="w-5 h-5 text-[#7B287D]" />
                  </div>
                  <div className="flex flex-col min-w-0">
                    <span className="text-xs font-black uppercase tracking-[0.12em] text-brand-dark/55">
                      {ex.type}
                    </span>
                    <h3 className="font-heading font-black text-lg leading-snug">
                      {ex.label}
                    </h3>
                  </div>
                </div>
                <span
                  className={cn(
                    'px-3 py-1 rounded-full border-2 text-xs font-black uppercase tracking-[0.12em] flex items-center gap-1.5 shrink-0',
                    solvedIds.has(ex.id)
                      ? 'bg-green-100 border-green-700 text-green-800'
                      : 'bg-slate-100 border-brand-dark/25 text-brand-dark/65'
                  )}
                >
                  {solvedIds.has(ex.id) ? (
                    <>
                      <CheckCircle className="w-3.5 h-3.5" /> Solved
                    </>
                  ) : (
                    'Unsolved'
                  )}
                </span>
              </div>

              <div className="prose-reading bg-slate-50 px-4 py-3 rounded-neo-sm border-l-3 border-brand-dark/25 mb-4">
                <RichText text={ex.instruction} />
              </div>

              <ProgressiveHint hints={ex.hints || []} />

              {activeTab === 'math' && (
                <div className="mt-6 space-y-4">
                  {ex.type === 'math-matrix' ? (
                    <div className="space-y-4">
                      <MatrixInput
                        rows={ex.rows ?? 2}
                        cols={ex.cols ?? 2}
                        value={
                          matrixAnswers[ex.id] ||
                          createEmptyMatrix(ex.rows ?? 2, ex.cols ?? 2)
                        }
                        onChange={(grid) =>
                          setMatrixAnswers((prev) => ({ ...prev, [ex.id]: grid }))
                        }
                        ariaLabelPrefix={`Math matrix for ${ex.id}`}
                      />
                      <div>
                        <button
                          onClick={() =>
                            handleCheckAnswer(
                              ex,
                              'practice-math',
                              matrixAnswers[ex.id] ||
                                createEmptyMatrix(ex.rows ?? 2, ex.cols ?? 2)
                            )
                          }
                          disabled={
                            isChecking ||
                            !isMatrixFilled(
                              matrixAnswers[ex.id] ||
                                createEmptyMatrix(ex.rows ?? 2, ex.cols ?? 2)
                            )
                          }
                          className="px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-40 flex items-center justify-center gap-2"
                        >
                          {isChecking && <Loader2 className="w-4 h-4 animate-spin" />}
                          Check Answer
                        </button>
                      </div>
                    </div>
                  ) : ex.type === 'math-expression' ? (
                    <div className="flex flex-col sm:flex-row items-start gap-3">
                      <ExpressionInput
                        value={answers[ex.id] || ''}
                        onChange={(val) => handleInputChange(ex.id, val)}
                        variables={ex.variables}
                        ariaLabel={`Symbolic math expression for ${ex.id}`}
                      />
                      <button
                        onClick={() => handleCheckAnswer(ex, 'practice-math', answers[ex.id] || '')}
                        disabled={isChecking || !(answers[ex.id] || '').trim()}
                        className="px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-40 flex items-center justify-center gap-2 shrink-0"
                      >
                        {isChecking && <Loader2 className="w-4 h-4 animate-spin" />}
                        Check Answer
                      </button>
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      <div className="flex flex-col sm:flex-row gap-3">
                        <input
                          type="text"
                          value={answers[ex.id] || ''}
                          onChange={(e) => handleInputChange(ex.id, e.target.value)}
                          placeholder="Enter your answer..."
                          aria-label={`Math answer for ${ex.id}`}
                          className="flex-1 min-h-[44px] px-4 py-2.5 border-2 border-brand-dark rounded-neo font-medium text-base focus:outline-none focus:border-[#7B287D]"
                        />
                        <button
                          type="button"
                          onClick={() => handleCheckAnswer(ex, 'practice-math', answers[ex.id] || '')}
                          disabled={isChecking || !(answers[ex.id] || '').trim()}
                          className="min-h-[44px] px-6 py-2.5 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-[0.12em] shadow-[3px_3px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2 shrink-0"
                        >
                          {isChecking && <Loader2 className="w-4 h-4 animate-spin" />}
                          Check Answer
                        </button>
                      </div>
                      {!(answers[ex.id] || '').trim() && (
                        <p className="text-xs font-medium text-brand-dark/60">
                          Type an answer first to enable checking.
                        </p>
                      )}
                    </div>
                  )}
                  {feedback && (
                    <div
                      className={cn(
                        'p-4 rounded-neo border-3 flex items-start gap-3 text-xs font-bold',
                        feedback.correct
                          ? 'bg-green-50 border-green-700 text-green-900'
                          : feedback.parseError
                            ? 'bg-amber-50 border-amber-600 text-amber-900'
                            : 'bg-red-50 border-red-700 text-red-900'
                      )}
                    >
                      {feedback.correct ? (
                        <CheckCircle className="w-4 h-4 shrink-0 mt-0.5 text-green-700" />
                      ) : feedback.parseError ? (
                        <HelpCircle className="w-4 h-4 shrink-0 mt-0.5 text-amber-700" />
                      ) : (
                        <XCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-700" />
                      )}
                      <div>
                        <p className="uppercase tracking-widest text-xs font-black mb-1">
                          {feedback.correct
                            ? 'Correct'
                            : feedback.parseError
                              ? 'Check syntax'
                              : 'Incorrect'}
                        </p>
                        {feedback.explanation && <RichText text={feedback.explanation} />}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {activeTab === 'concept' && (
                <div className="mt-6 space-y-4">
                  <div className="grid grid-cols-1 gap-3">
                    {(ex.options || []).map((opt, idx) => {
                      const isSelected = conceptChoices[ex.id] === idx;
                      return (
                        <button
                          key={idx}
                          onClick={() =>
                            setConceptChoices((prev) => ({ ...prev, [ex.id]: idx }))
                          }
                          className={cn(
                            'min-h-[44px] p-3.5 text-left rounded-neo-sm font-medium text-base transition-colors border-l-3',
                            isSelected
                              ? 'bg-[#7B287D] text-white border-brand-dark'
                              : 'bg-slate-50 text-brand-dark border-brand-dark/20 hover:bg-[#F1D6FF]/35'
                          )}
                        >
                          <RichText text={opt} />
                        </button>
                      );
                    })}
                  </div>
                  <button
                    onClick={() =>
                      handleCheckAnswer(ex, 'practice-concept', conceptChoices[ex.id])
                    }
                    disabled={isChecking || conceptChoices[ex.id] === undefined}
                    className="px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-40 flex items-center gap-2"
                  >
                    {isChecking && <Loader2 className="w-4 h-4 animate-spin" />}
                    Check Answer
                  </button>
                  {feedback && (
                    <div
                      className={cn(
                        'p-4 rounded-neo border-3 flex items-start gap-3 text-xs font-bold',
                        feedback.correct
                          ? 'bg-green-50 border-green-700 text-green-900'
                          : 'bg-red-50 border-red-700 text-red-900'
                      )}
                    >
                      {feedback.correct ? (
                        <CheckCircle className="w-4 h-4 shrink-0 mt-0.5 text-green-700" />
                      ) : (
                        <XCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-700" />
                      )}
                      <div>
                        <p className="uppercase tracking-widest text-xs font-black mb-1">
                          {feedback.correct ? 'Correct' : 'Incorrect'}
                        </p>
                        {feedback.explanation && <RichText text={feedback.explanation} />}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {activeTab === 'coding' && (
                <div className="mt-8 flex flex-col gap-4">
                  <div className="w-full min-h-[200px] bg-[#1E1E2F] border-3 border-brand-dark rounded-neo overflow-hidden shadow-[4px_4px_0px_0px_] font-code text-sm relative">
                    <div className="flex items-center justify-between px-6 py-3 bg-brand-dark/20 border-b-2 border-brand-dark/30">
                      <span className="text-xs text-white/40 uppercase font-black tracking-widest flex items-center gap-2">
                        <div className="w-2 h-2 rounded-full bg-yellow-500" /> python kernel
                      </span>
                      <div className="flex items-center gap-3">
                        <button
                          onClick={() => handleFetchSolution(ex.id)}
                          disabled={loadingSolutionId === ex.id}
                          className="flex items-center gap-1.5 px-3 py-1.5 bg-purple-500/20 hover:bg-purple-500/30 text-purple-200 border border-purple-400/30 rounded-neo-sm text-xs font-black uppercase tracking-widest transition-all"
                        >
                          <Eye className="w-3 h-3" /> Show Solution
                        </button>
                        <button
                          onClick={() => resetToStarter(ex.id)}
                          title="Reset Code"
                          className="flex items-center gap-1.5 px-3 py-1.5 bg-red-500/10 hover:bg-red-500/20 text-red-400 border border-red-500/30 rounded-neo-sm text-xs font-black uppercase tracking-widest transition-all"
                        >
                          <RotateCcw className="w-3 h-3" /> Reset
                        </button>
                        <button
                          onClick={() => resetKernel()}
                          title="Restart Kernel"
                          className="p-1.5 hover:bg-yellow-500/20 text-white/40 hover:text-yellow-400 rounded transition-all"
                        >
                          <RefreshCw className="w-4 h-4" />
                        </button>
                        <button
                          onClick={() => handleRunCode(ex.id)}
                          disabled={isExecuting}
                          className="flex items-center gap-2 px-5 py-2 bg-[#7B287D] hover:bg-[#923494] text-white rounded-neo-sm border-2 border-brand-dark/20 text-xs font-black uppercase tracking-widest shadow-lg active:scale-95 disabled:opacity-50 transition-all"
                        >
                          {isExecuting ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : (
                            <Play className="w-3 h-3" />
                          )}
                          {isExecuting ? 'Running...' : 'Run Code'}
                        </button>
                      </div>
                    </div>
                    <Editor
                      height="200px"
                      defaultLanguage="python"
                      theme="vs-dark"
                      value={answers[ex.id] || ''}
                      onChange={(value) => handleInputChange(ex.id, value || '')}
                      options={{
                        minimap: { enabled: false },
                        fontSize: 14,
                        lineNumbers: 'on',
                        scrollBeyondLastLine: false,
                        padding: { top: 20, bottom: 20 },
                        fontFamily: '"JetBrains Mono", monospace',
                        renderLineHighlight: 'all',
                        contextmenu: false,
                      }}
                    />
                  </div>

                  {solutionState?.error && (
                    <div className="p-4 bg-orange-50 border-2 border-orange-400 rounded-neo text-xs font-bold text-orange-900">
                      {solutionState.error}
                    </div>
                  )}

                  {solutionState?.text && (
                    <div className="p-5 bg-purple-50 border-3 border-purple-400 rounded-neo shadow-[4px_4px_0px_0px_#CDB4DB]">
                      <p className="text-xs font-black uppercase text-purple-700 tracking-widest mb-2">
                        Reference Solution
                      </p>
                      <pre className="text-xs font-mono bg-white p-4 rounded border border-purple-200 whitespace-pre-wrap text-brand-dark">
                        {solutionState.text}
                      </pre>
                    </div>
                  )}

                  {pyodideLoading && (
                    <div className="p-4 bg-blue-50 border-2 border-blue-400 rounded-neo flex items-center gap-3 text-xs font-bold text-blue-900">
                      <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                      <span>{pyodideLoadingMessage || 'Loading Python... first time takes ~10 s'}</span>
                    </div>
                  )}

                  {pyodideError && (
                    <div
                      role="alert"
                      className="p-4 bg-red-50 border-2 border-red-600 rounded-neo text-xs font-bold text-red-900"
                    >
                      {pyodideError}
                    </div>
                  )}

                  {(output || isExecuting) && (
                    <div className="w-full bg-[#0F0F17] border-3 border-brand-dark rounded-neo p-6 font-code text-xs animate-in slide-in-from-top-2 duration-200 shadow-[4px_4px_0px_0px_]">
                      <div className="flex items-center gap-2 mb-3 text-white/30 uppercase font-black tracking-widest">
                        <Terminal className="w-3.5 h-3.5" /> Runtime Output
                      </div>
                      {isExecuting && !output && (
                        <div className="text-yellow-400/80 animate-pulse font-bold">
                          {pyodideLoadingMessage || 'Running Python code...'}
                        </div>
                      )}
                      {output?.stdout && (
                        <pre className="text-green-400 whitespace-pre-wrap font-bold leading-relaxed">
                          {output.stdout}
                        </pre>
                      )}
                      {output?.stderr && (
                        <pre className="text-red-400 whitespace-pre-wrap font-bold leading-relaxed">
                          {output.stderr}
                        </pre>
                      )}
                      {output && output.testsPassed !== undefined && (
                        <div
                          className={cn(
                            'mt-3 pt-3 border-t border-white/10 font-black uppercase tracking-widest text-xs',
                            output.testsPassed ? 'text-green-400' : 'text-red-400'
                          )}
                        >
                          {output.testsPassed ? 'All tests passed' : 'Tests failed'}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="flex flex-col items-center gap-3 pt-12 border-t-4 border-brand-dark/10">
        <p className="text-xs font-black uppercase tracking-widest text-brand-dark/50">
          Exercises solved: {solvedCount} / {currentExercises.length}
        </p>
        <button
          onClick={() => setIsDone(true)}
          disabled={!allSolved && !isCompleted}
          className="bg-[#7B287D] text-white border-3 border-brand-dark px-16 py-5 rounded-neo font-heading font-black uppercase text-sm tracking-widest shadow-[4px_4px_0px_0px_] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center gap-3 group disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <CheckCircle className="w-6 h-6" />
          {isCompleted ? 'Re-Finish Practice' : 'Complete Practice'}
        </button>
      </div>
    </div>
  );
}
