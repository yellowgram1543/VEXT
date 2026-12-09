'use client';

import React, { useState } from 'react';
import { CheckCircle2, XCircle, Loader2, HelpCircle, Eye } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import MatrixInput, { createEmptyMatrix, isMatrixFilled } from '@/components/ui/MatrixInput';

export interface QuickCheckData {
  question?: string;
  format?: 'numeric' | 'choice' | 'multi' | 'matrix';
  options?: string[];
  rows?: number;
  cols?: number;
}

interface CheckResponse {
  correct: boolean;
  explanation?: string;
  reveal?: unknown;
}

function formatReveal(format: string, reveal: unknown, options?: string[]): string {
  if (format === 'choice' && typeof reveal === 'number' && options?.[reveal]) {
    return options[reveal];
  }
  if (format === 'multi' && Array.isArray(reveal) && options) {
    return reveal.map((idx) => options[Number(idx)] ?? String(idx)).join(', ');
  }
  if (format === 'matrix' && Array.isArray(reveal)) {
    return (reveal as unknown[][]).map((row) => `[${row.join(', ')}]`).join(' ; ');
  }
  return String(reveal ?? '');
}

export default function QuickCheckBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: QuickCheckData;
}) {
  const format = data?.format || 'numeric';
  const rows = data?.rows ?? 2;
  const cols = data?.cols ?? 2;

  const [numericVal, setNumericVal] = useState('');
  const [choiceVal, setChoiceVal] = useState<number | null>(null);
  const [multiVal, setMultiVal] = useState<number[]>([]);
  const [matrixVal, setMatrixVal] = useState<string[][]>(() => createEmptyMatrix(rows, cols));

  const [checking, setChecking] = useState(false);
  const [wrongTries, setWrongTries] = useState(0);
  const [result, setResult] = useState<CheckResponse | null>(null);
  const [showAnswer, setShowAnswer] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const canSubmit = (() => {
    if (checking) return false;
    if (format === 'numeric') return numericVal.trim().length > 0;
    if (format === 'choice') return choiceVal !== null;
    if (format === 'multi') return multiVal.length > 0;
    if (format === 'matrix') return isMatrixFilled(matrixVal);
    return false;
  })();

  const getValue = () => {
    if (format === 'numeric') return numericVal.trim();
    if (format === 'choice') return choiceVal;
    if (format === 'multi') return multiVal;
    if (format === 'matrix') return matrixVal;
    return null;
  };

  const handleCheck = async () => {
    if (!canSubmit || !chapterId || !id) return;
    setChecking(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: getValue(),
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as CheckResponse & { error?: string };
      if (!res.ok) {
        setErrorMsg(payload.error || `Could not check answer (${res.status})`);
        return;
      }
      setResult(payload);
      if (!payload.correct) {
        setWrongTries((n) => n + 1);
      } else {
        setShowAnswer(true);
      }
    } catch {
      setErrorMsg('Network error while checking answer.');
    } finally {
      setChecking(false);
    }
  };

  const toggleMulti = (idx: number) => {
    setMultiVal((prev) =>
      prev.includes(idx) ? prev.filter((i) => i !== idx) : [...prev, idx].sort((a, b) => a - b)
    );
  };

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#F1D6FF] px-5 py-3 border-b-3 border-brand-dark flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <HelpCircle className="w-4 h-4 text-[#7B287D] shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest text-[#330C2F]">
            <RichText text={title || 'Quick Check'} />
          </span>
        </div>
        <span className="text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
          {format}
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-5">
        {data?.question ? (
          <div className="text-base font-black text-brand-dark leading-snug">
            <RichText text={data.question} />
          </div>
        ) : (
          process.env.NODE_ENV !== 'production' && (
            <span className="font-code text-xs text-slate-400">missing: data.question</span>
          )
        )}

        {format === 'numeric' && (
          <input
            type="text"
            value={numericVal}
            onChange={(e) => setNumericVal(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && canSubmit) void handleCheck();
            }}
            placeholder="Type your answer (decimals or fractions like 1/2)..."
            aria-label="Quick check numeric answer"
            className="w-full px-4 py-3 border-3 border-brand-dark rounded-neo-sm font-code font-bold text-sm bg-slate-50 focus:bg-white focus:outline-none focus:border-[#7B287D]"
          />
        )}

        {format === 'choice' && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3" role="radiogroup" aria-label="Answer choices">
            {(data?.options || []).map((opt, idx) => {
              const selected = choiceVal === idx;
              return (
                <button
                  key={idx}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  onClick={() => setChoiceVal(idx)}
                  className={cn(
                    'p-3.5 text-left border-3 border-brand-dark rounded-neo-sm font-bold text-sm transition-all flex items-center gap-2.5',
                    selected
                      ? 'bg-[#7B287D] text-white shadow-[3px_3px_0px_0px_#330C2F]'
                      : 'bg-white text-brand-dark hover:bg-[#F1D6FF]/30 shadow-[3px_3px_0px_0px_#330C2F]'
                  )}
                >
                  <span
                    className={cn(
                      'w-5 h-5 rounded-full border-2 flex items-center justify-center text-[10px] font-black shrink-0',
                      selected
                        ? 'border-white bg-white text-[#7B287D]'
                        : 'border-brand-dark/40 text-brand-dark/60'
                    )}
                  >
                    {selected ? '✓' : idx + 1}
                  </span>
                  <span className="min-w-0">
                    <RichText text={opt} />
                  </span>
                </button>
              );
            })}
          </div>
        )}

        {format === 'multi' && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3" role="group" aria-label="Select all that apply">
            {(data?.options || []).map((opt, idx) => {
              const selected = multiVal.includes(idx);
              return (
                <button
                  key={idx}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => toggleMulti(idx)}
                  className={cn(
                    'p-3.5 text-left border-3 border-brand-dark rounded-neo-sm font-bold text-sm transition-all flex items-center gap-2.5',
                    selected
                      ? 'bg-[#7B287D] text-white shadow-[3px_3px_0px_0px_#330C2F]'
                      : 'bg-white text-brand-dark hover:bg-[#F1D6FF]/30 shadow-[3px_3px_0px_0px_#330C2F]'
                  )}
                >
                  <span
                    className={cn(
                      'w-5 h-5 rounded border-2 flex items-center justify-center text-[10px] font-black shrink-0',
                      selected
                        ? 'border-white bg-white text-[#7B287D]'
                        : 'border-brand-dark/40 text-transparent'
                    )}
                  >
                    ✓
                  </span>
                  <span className="min-w-0">
                    <RichText text={opt} />
                  </span>
                </button>
              );
            })}
          </div>
        )}

        {format === 'matrix' && (
          <MatrixInput
            rows={rows}
            cols={cols}
            value={matrixVal}
            onChange={setMatrixVal}
            ariaLabelPrefix={title || 'Quick check matrix'}
          />
        )}

        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            onClick={() => void handleCheck()}
            disabled={!canSubmit || !chapterId || !id}
            className="px-6 py-2.5 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-35 flex items-center gap-2"
          >
            {checking && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
            Check Answer
          </button>

          {wrongTries >= 2 && result && !result.correct && result.reveal !== undefined && !showAnswer && (
            <button
              type="button"
              onClick={() => setShowAnswer(true)}
              className="inline-flex items-center gap-1.5 text-xs font-black uppercase tracking-widest text-[#7B287D] underline underline-offset-4 hover:text-[#330C2F]"
            >
              <Eye className="w-3.5 h-3.5" aria-hidden="true" /> Show answer
            </button>
          )}
        </div>

        {errorMsg && (
          <div role="alert" className="p-3 bg-red-50 border-2 border-red-600 rounded-neo-sm text-xs font-bold text-red-900">
            {errorMsg}
          </div>
        )}

        {result && (
          <div
            role="status"
            className={cn(
              'p-4 rounded-neo-sm border-3 flex items-start gap-3 text-xs sm:text-sm font-bold',
              result.correct
                ? 'bg-green-50 border-green-700 text-green-950'
                : 'bg-red-50 border-red-700 text-red-950'
            )}
          >
            {result.correct ? (
              <CheckCircle2 className="w-5 h-5 text-green-700 shrink-0 mt-0.5" aria-hidden="true" />
            ) : (
              <XCircle className="w-5 h-5 text-red-700 shrink-0 mt-0.5" aria-hidden="true" />
            )}
            <div className="space-y-1.5 min-w-0">
              <p className="text-[11px] font-black uppercase tracking-widest">
                {result.correct ? '✓ Correct' : `✗ Not quite (try ${wrongTries})`}
              </p>
              {(result.correct || showAnswer) && result.reveal !== undefined && (
                <div className="text-xs font-black text-brand-dark">
                  Answer: <RichText text={formatReveal(format, result.reveal, data?.options)} />
                </div>
              )}
              {(result.correct || showAnswer) && result.explanation && (
                <div className="text-brand-dark/80 font-medium leading-relaxed">
                  <RichText text={result.explanation} />
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
