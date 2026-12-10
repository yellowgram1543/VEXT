'use client';

import React, { useState } from 'react';
import Link from 'next/link';
import {
  CheckCircle2,
  XCircle,
  ArrowRight,
  RotateCw,
  Sparkles,
  BookOpen,
} from 'lucide-react';
import RichText from '@/components/RichText';
import MatrixInput, { createEmptyMatrix, isMatrixFilled } from '@/components/ui/MatrixInput';
import type { HydratedReviewItem } from '@/lib/review-queue';
import { cn } from '@/lib/utils';

export default function ReviewSession({ initialItems }: { initialItems: HydratedReviewItem[] }) {
  const [items] = useState<HydratedReviewItem[]>(initialItems);
  const [index, setIndex] = useState(0);
  const [selectedChoice, setSelectedChoice] = useState<number | null>(null);
  const [multiChoices, setMultiChoices] = useState<number[]>([]);
  const [textVal, setTextVal] = useState('');
  const [matrixVal, setMatrixVal] = useState<string[][]>([]);
  const [flipped, setFlipped] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<{
    correct: boolean;
    explanation?: string;
    nextIntervalDays: number;
  } | null>(null);
  const [completedCount, setCompletedCount] = useState(0);

  if (items.length === 0 || index >= items.length) {
    return (
      <div className="bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[8px_8px_0px_0px_#330C2F] space-y-5">
        <div className="w-14 h-14 mx-auto rounded-full bg-emerald-100 border-3 border-brand-dark flex items-center justify-center">
          <Sparkles className="w-7 h-7 text-emerald-700" />
        </div>
        <h2 className="text-2xl font-heading font-black uppercase text-brand-dark">
          {completedCount > 0 ? 'Review Session Complete!' : 'All Caught Up!'}
        </h2>
        <p className="text-sm font-bold text-slate-600 max-w-md mx-auto">
          {completedCount > 0
            ? `You reviewed ${completedCount} item${completedCount === 1 ? '' : 's'}. Intervals updated using SM-2-lite (1 → 3 → 7 → 16 → 35 days).`
            : 'No spaced-repetition items are due right now. Missed quiz questions, quick-checks, or flip cards marked "Review again" will appear here.'}
        </p>
        <Link
          href="/"
          className="inline-flex items-center gap-2 px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F]"
        >
          Back to Dashboard <ArrowRight className="w-4 h-4" />
        </Link>
      </div>
    );
  }

  const current = items[index];

  const submitAnswer = async (payload: { value?: unknown; selfCorrect?: boolean }) => {
    if (submitting) return;
    setSubmitting(true);
    try {
      const res = await fetch('/api/review', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          reviewId: current.id,
          ...payload,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setResult({
          correct: Boolean(data.correct),
          explanation: data.explanation,
          nextIntervalDays: data.nextIntervalDays,
        });
        setCompletedCount((c) => c + 1);
      }
    } finally {
      setSubmitting(false);
    }
  };

  const advanceNext = () => {
    setIndex((i) => i + 1);
    setSelectedChoice(null);
    setMultiChoices([]);
    setTextVal('');
    setMatrixVal([]);
    setFlipped(false);
    setResult(null);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-black uppercase tracking-wider text-slate-600">
        <span>
          Item {index + 1} of {items.length} · Interval {current.interval}d
        </span>
        <Link
          href={`/chapters/${current.chapterSlug}`}
          className="inline-flex items-center gap-1.5 text-[#7B287D] hover:underline"
        >
          <BookOpen className="w-3.5 h-3.5" /> {current.chapterTitle}
        </Link>
      </div>

      <div className="bg-white border-3 border-brand-dark rounded-neo p-6 sm:p-8 shadow-[8px_8px_0px_0px_#330C2F] space-y-6">
        {/* Quiz or Quick-Check */}
        {(current.quizQuestion || current.quickCheck) && (() => {
          const q = current.quizQuestion;
          const qc = current.quickCheck;
          const prompt = q ? q.question : qc!.question;
          const isNumeric = q ? q.type === 'numerical' : qc!.format === 'numeric';
          const isMatrix = q ? q.type === 'matrix' : qc!.format === 'matrix';
          const isMulti = q ? q.type === 'multi-select' : qc!.format === 'multi';
          const options = q ? q.options : qc!.options;
          const rows = q ? q.rows ?? 2 : qc!.rows ?? 2;
          const cols = q ? q.cols ?? 2 : qc!.cols ?? 2;
          const curMat = matrixVal.length > 0 ? matrixVal : createEmptyMatrix(rows, cols);

          return (
            <div className="space-y-5">
              <div className="inline-block px-2.5 py-0.5 bg-[#F1D6FF] border-2 border-brand-dark rounded text-[10px] font-black uppercase text-brand-dark">
                {current.kind === 'quiz' ? 'Quiz Recall' : 'Quick Check'}
              </div>

              <div className="text-lg font-bold text-brand-dark leading-relaxed">
                <RichText text={prompt} />
              </div>

              {isNumeric ? (
                <input
                  type="text"
                  value={textVal}
                  disabled={Boolean(result)}
                  onChange={(e) => setTextVal(e.target.value)}
                  placeholder="Enter your answer..."
                  className="w-full px-4 py-3 border-3 border-brand-dark rounded-neo font-mono font-bold text-sm"
                />
              ) : isMatrix ? (
                <MatrixInput
                  rows={rows}
                  cols={cols}
                  value={curMat}
                  onChange={setMatrixVal}
                  disabled={Boolean(result)}
                  ariaLabelPrefix="Review matrix"
                />
              ) : isMulti && options ? (
                <div className="space-y-2">
                  {options.map((opt, idx) => {
                    const checked = multiChoices.includes(idx);
                    return (
                      <button
                        key={idx}
                        type="button"
                        disabled={Boolean(result)}
                        onClick={() =>
                          setMultiChoices((prev) =>
                            prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx]
                          )
                        }
                        className={cn(
                          'w-full p-3.5 text-left border-2 border-brand-dark rounded-neo font-bold text-sm flex items-center gap-3',
                          checked ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark hover:bg-slate-50'
                        )}
                      >
                        <span className="font-mono text-xs">{checked ? '[✓]' : '[ ]'}</span>
                        <RichText text={opt} />
                      </button>
                    );
                  })}
                </div>
              ) : options ? (
                <div className="space-y-2">
                  {options.map((opt, idx) => (
                    <button
                      key={idx}
                      type="button"
                      disabled={Boolean(result)}
                      onClick={() => setSelectedChoice(idx)}
                      className={cn(
                        'w-full p-3.5 text-left border-2 border-brand-dark rounded-neo font-bold text-sm',
                        selectedChoice === idx
                          ? 'bg-[#7B287D] text-white'
                          : 'bg-white text-brand-dark hover:bg-slate-50'
                      )}
                    >
                      <RichText text={opt} />
                    </button>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-500">
                  Self-check item — click Submit when ready.
                </p>
              )}

              {!result && (
                <button
                  type="button"
                  disabled={
                    submitting ||
                    (isNumeric && !textVal.trim()) ||
                    (isMatrix && !isMatrixFilled(curMat)) ||
                    (!isNumeric && !isMatrix && !isMulti && options && selectedChoice === null)
                  }
                  onClick={() => {
                    const val = isNumeric
                      ? textVal
                      : isMatrix
                        ? curMat
                        : isMulti
                          ? multiChoices
                          : selectedChoice;
                    submitAnswer({ value: val });
                  }}
                  className="px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] disabled:opacity-40"
                >
                  Check Recall
                </button>
              )}
            </div>
          );
        })()}

        {/* Flip Card */}
        {current.flipCard && (
          <div className="space-y-5">
            <div className="inline-block px-2.5 py-0.5 bg-[#A7C7E7] border-2 border-brand-dark rounded text-[10px] font-black uppercase text-brand-dark">
              Flashcard Recall
            </div>

            <button
              type="button"
              onClick={() => setFlipped((f) => !f)}
              className="w-full min-h-[150px] p-6 border-3 border-brand-dark rounded-neo bg-slate-50 hover:bg-[#F1D6FF]/35 flex flex-col items-center justify-center text-center gap-3 transition-colors"
            >
              <span className="text-[10px] font-black uppercase tracking-widest text-slate-500 flex items-center gap-1">
                <RotateCw className="w-3 h-3" /> {flipped ? 'Answer' : 'Tap to reveal answer'}
              </span>
              <div className="text-lg font-black text-brand-dark">
                <RichText text={flipped ? current.flipCard.back : current.flipCard.front} />
              </div>
            </button>

            {flipped && !result && (
              <div className="flex flex-wrap gap-3 justify-center">
                <button
                  type="button"
                  onClick={() => submitAnswer({ selfCorrect: false })}
                  className="px-5 py-2.5 bg-amber-100 text-amber-950 border-2 border-brand-dark rounded-neo font-black text-xs uppercase"
                >
                  Missed it (reset to 1d)
                </button>
                <button
                  type="button"
                  onClick={() => submitAnswer({ selfCorrect: true })}
                  className="px-5 py-2.5 bg-emerald-600 text-white border-2 border-brand-dark rounded-neo font-black text-xs uppercase"
                >
                  Got it!
                </button>
              </div>
            )}
          </div>
        )}

        {/* Result Banner */}
        {result && (
          <div
            className={cn(
              'p-4 rounded-neo border-3 flex flex-col gap-3',
              result.correct
                ? 'bg-emerald-50 border-emerald-700 text-emerald-950'
                : 'bg-rose-50 border-rose-700 text-rose-950'
            )}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-black text-xs uppercase">
                {result.correct ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-700" />
                ) : (
                  <XCircle className="w-4 h-4 text-rose-700" />
                )}
                {result.correct ? 'Nice recall!' : 'Needs another pass'}
              </div>
              <span className="text-[11px] font-mono font-bold">
                Next review in {result.nextIntervalDays} day{result.nextIntervalDays === 1 ? '' : 's'}
              </span>
            </div>

            {result.explanation && (
              <div className="text-xs font-medium leading-relaxed">
                <RichText text={result.explanation} />
              </div>
            )}

            <button
              type="button"
              onClick={advanceNext}
              className="self-end px-5 py-2 bg-brand-dark text-white rounded-neo text-xs font-black uppercase flex items-center gap-1.5"
            >
              Next Item <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
