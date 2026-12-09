'use client';

import React, { useState } from 'react';
import { CheckCircle2, XCircle, Loader2, PenTool, Eye } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import MatrixInput, { createEmptyMatrix, isMatrixFilled } from '@/components/ui/MatrixInput';

export interface FillStepItem {
  content?: string;
  blank?: boolean;
  prompt?: string;
  format?: 'numeric' | 'choice' | 'expression' | 'matrix';
  options?: string[];
  rows?: number;
  cols?: number;
}

export interface FillStepData {
  steps?: FillStepItem[];
  explanation?: string;
}

interface BlankState {
  value: string | number | string[][] | null;
  solved: boolean;
  revealed: boolean;
  wrongTries: number;
  checking: boolean;
  revealValue?: unknown;
  explanation?: string;
  lastError?: string;
}

export default function FillStepBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: FillStepData;
}) {
  const steps = Array.isArray(data?.steps) ? data.steps : [];

  const [blanks, setBlanks] = useState<Record<number, BlankState>>(() => {
    const init: Record<number, BlankState> = {};
    steps.forEach((s, idx) => {
      if (s.blank) {
        init[idx] = {
          value:
            s.format === 'matrix'
              ? createEmptyMatrix(s.rows ?? 2, s.cols ?? 2)
              : s.format === 'choice'
                ? null
                : '',
          solved: false,
          revealed: false,
          wrongTries: 0,
          checking: false,
        };
      }
    });
    return init;
  });

  // Steps stay hidden after the first unresolved blank
  let maxVisibleIdx = steps.length - 1;
  for (let i = 0; i < steps.length; i += 1) {
    if (steps[i].blank) {
      const st = blanks[i];
      if (!st?.solved && !st?.revealed) {
        maxVisibleIdx = i;
        break;
      }
    }
  }

  const updateBlank = (idx: number, patch: Partial<BlankState>) => {
    setBlanks((prev) => ({
      ...prev,
      [idx]: { ...(prev[idx] || { value: '', solved: false, revealed: false, wrongTries: 0, checking: false }), ...patch },
    }));
  };

  const handleCheckBlank = async (idx: number, step: FillStepItem) => {
    const st = blanks[idx];
    if (!st || !chapterId || !id) return;

    updateBlank(idx, { checking: true, lastError: undefined });
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: { [idx]: st.value },
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as {
        correct?: boolean;
        explanation?: string;
        reveal?: unknown;
        error?: string;
      };
      if (!res.ok) {
        updateBlank(idx, { checking: false, lastError: payload.error || `Error ${res.status}` });
        return;
      }
      if (payload.correct) {
        updateBlank(idx, {
          checking: false,
          solved: true,
          revealValue: payload.reveal,
          explanation: payload.explanation,
        });
      } else {
        updateBlank(idx, {
          checking: false,
          wrongTries: st.wrongTries + 1,
          revealValue: payload.reveal,
          explanation: payload.explanation,
        });
      }
    } catch {
      updateBlank(idx, { checking: false, lastError: 'Network error while checking step.' });
    }
    void step;
  };

  const allComplete = steps.every((s, idx) => !s.blank || blanks[idx]?.solved || blanks[idx]?.revealed);

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#A7C7E7] px-5 py-3 border-b-3 border-brand-dark flex items-center gap-2">
        <PenTool className="w-4 h-4 text-brand-dark shrink-0" aria-hidden="true" />
        <span className="text-xs font-black uppercase tracking-widest text-brand-dark">
          <RichText text={title || 'Fill in the Missing Step'} />
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-4">
        {steps.slice(0, maxVisibleIdx + 1).map((step, idx) => {
          if (!step.blank) {
            return (
              <div key={idx} className="flex items-start gap-3">
                <span className="w-6 h-6 rounded-full border-2 border-brand-dark bg-slate-100 text-[10px] font-black flex items-center justify-center shrink-0 mt-0.5">
                  {idx + 1}
                </span>
                <div className="text-sm sm:text-base font-bold text-brand-dark/85">
                  <RichText text={step.content || ''} />
                </div>
              </div>
            );
          }

          const st = blanks[idx];
          const fmt = step.format || 'numeric';
          const canCheck =
            !st?.checking &&
            Boolean(chapterId && id) &&
            (fmt === 'matrix'
              ? Array.isArray(st?.value) && isMatrixFilled(st.value)
              : fmt === 'choice'
                ? st?.value !== null && st?.value !== undefined
                : typeof st?.value === 'string' && st.value.trim().length > 0);

          return (
            <div
              key={idx}
              className={cn(
                'p-4 rounded-neo-sm border-3 space-y-3',
                st?.solved
                  ? 'bg-green-50 border-green-700'
                  : st?.revealed
                    ? 'bg-amber-50 border-amber-600'
                    : 'bg-[#F1D6FF]/25 border-[#7B287D]'
              )}
            >
              <div className="flex items-center gap-2.5">
                <span className="w-6 h-6 rounded-full bg-[#7B287D] text-white text-[10px] font-black flex items-center justify-center shrink-0">
                  {idx + 1}
                </span>
                <div className="text-sm font-black text-brand-dark">
                  <RichText text={step.prompt || 'Complete this step:'} />
                </div>
              </div>

              {!st?.solved && !st?.revealed && (
                <div className="space-y-3 pl-8">
                  {(fmt === 'numeric' || fmt === 'expression') && (
                    <input
                      type="text"
                      value={typeof st?.value === 'string' ? st.value : ''}
                      onChange={(e) => updateBlank(idx, { value: e.target.value })}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && canCheck) void handleCheckBlank(idx, step);
                      }}
                      placeholder={fmt === 'expression' ? 'Enter expression...' : 'Enter value...'}
                      aria-label={`Step ${idx + 1} answer`}
                      className="w-full max-w-sm px-3 py-2 border-2 border-brand-dark rounded-neo-sm font-code font-bold text-sm bg-white focus:outline-none focus:border-[#7B287D]"
                    />
                  )}

                  {fmt === 'choice' && (
                    <div className="flex flex-wrap gap-2">
                      {(step.options || []).map((opt, oIdx) => {
                        const selected = st?.value === oIdx;
                        return (
                          <button
                            key={oIdx}
                            type="button"
                            onClick={() => updateBlank(idx, { value: oIdx })}
                            className={cn(
                              'px-3.5 py-2 border-2 border-brand-dark rounded-neo-sm text-xs font-bold transition-colors',
                              selected ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark hover:bg-slate-50'
                            )}
                          >
                            <RichText text={opt} />
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {fmt === 'matrix' && (
                    <MatrixInput
                      rows={step.rows ?? 2}
                      cols={step.cols ?? 2}
                      value={Array.isArray(st?.value) ? st.value : createEmptyMatrix(step.rows ?? 2, step.cols ?? 2)}
                      onChange={(grid) => updateBlank(idx, { value: grid })}
                      ariaLabelPrefix={`Step ${idx + 1} matrix`}
                    />
                  )}

                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      type="button"
                      disabled={!canCheck}
                      onClick={() => void handleCheckBlank(idx, step)}
                      className="px-4 py-2 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo-sm font-black uppercase text-[10px] tracking-widest shadow-[3px_3px_0px_0px_#330C2F] disabled:opacity-35 flex items-center gap-1.5"
                    >
                      {st?.checking && <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
                      Check Step
                    </button>

                    {st && st.wrongTries >= 2 && st.revealValue !== undefined && (
                      <button
                        type="button"
                        onClick={() => updateBlank(idx, { revealed: true })}
                        className="inline-flex items-center gap-1 text-[11px] font-black uppercase tracking-widest text-[#7B287D] underline"
                      >
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" /> Reveal step
                      </button>
                    )}
                  </div>

                  {st && st.wrongTries > 0 && (
                    <p className="text-xs font-bold text-red-700 flex items-center gap-1.5">
                      <XCircle className="w-4 h-4 shrink-0" aria-hidden="true" /> Not quite — try again.
                    </p>
                  )}
                  {st?.lastError && <p className="text-xs font-bold text-red-700">{st.lastError}</p>}
                </div>
              )}

              {(st?.solved || st?.revealed) && (
                <div className="pl-8 flex items-center gap-2 text-xs font-black text-green-800">
                  <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>
                    {st.solved ? '✓ Correct: ' : 'Revealed: '}
                    {Array.isArray(st.revealValue)
                      ? JSON.stringify(st.revealValue)
                      : String(st.revealValue ?? st.value ?? '')}
                  </span>
                </div>
              )}
            </div>
          );
        })}

        {allComplete && data?.explanation && (
          <div className="mt-4 p-4 bg-green-50 border-2 border-green-700 rounded-neo-sm text-xs sm:text-sm font-bold text-green-950">
            <RichText text={data.explanation} />
          </div>
        )}
      </div>
    </div>
  );
}
