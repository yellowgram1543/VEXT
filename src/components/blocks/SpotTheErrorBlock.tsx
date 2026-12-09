'use client';

import React, { useState } from 'react';
import { Bug, CheckCircle2, XCircle, Loader2 } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface SpotTheErrorData {
  mode?: 'math' | 'code';
  lines?: string[];
  explanation?: string;
}

export default function SpotTheErrorBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: SpotTheErrorData;
}) {
  const mode = data?.mode === 'code' ? 'code' : 'math';
  const lines = Array.isArray(data?.lines) ? data.lines : [];

  const [checkingIdx, setCheckingIdx] = useState<number | null>(null);
  const [wrongClicks, setWrongClicks] = useState<number[]>([]);
  const [solved, setSolved] = useState(false);
  const [revealedLine, setRevealedLine] = useState<number | null>(null);
  const [explanation, setExplanation] = useState<string | null>(null);

  const handleClickLine = async (idx: number) => {
    if (solved || revealedLine !== null || checkingIdx !== null || !chapterId || !id) return;
    setCheckingIdx(idx);
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: idx,
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as {
        correct?: boolean;
        explanation?: string;
        reveal?: unknown;
      };
      if (payload.correct) {
        setSolved(true);
        setRevealedLine(typeof payload.reveal === 'number' ? payload.reveal : idx);
        if (payload.explanation) setExplanation(payload.explanation);
      } else {
        const nextWrong = [...wrongClicks, idx];
        setWrongClicks(nextWrong);
        if (typeof payload.reveal === 'number') {
          setRevealedLine(payload.reveal);
        }
        if (payload.explanation) {
          setExplanation(payload.explanation);
        }
      }
    } finally {
      setCheckingIdx(null);
    }
  };

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-amber-200 px-5 py-3 border-b-3 border-brand-dark flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Bug className="w-4 h-4 text-brand-dark shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest text-brand-dark">
            <RichText text={title || 'Spot the Error'} />
          </span>
        </div>
        <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/60">
          Click the wrong line
        </span>
      </div>

      <div className={cn('p-4 sm:p-5 space-y-2', mode === 'code' && 'bg-[#1e1e2f]')}>
        {lines.map((line, idx) => {
          const isErrorLine = revealedLine === idx;
          const wasWrongClick = wrongClicks.includes(idx) && !isErrorLine;
          const isChecking = checkingIdx === idx;

          return (
            <button
              key={idx}
              type="button"
              disabled={solved || revealedLine !== null || !chapterId || !id}
              onClick={() => void handleClickLine(idx)}
              className={cn(
                'w-full text-left px-3.5 py-2.5 rounded-neo-sm border-2 transition-all flex items-center gap-3',
                mode === 'code'
                  ? isErrorLine
                    ? 'bg-red-950/90 border-red-400 text-red-100'
                    : wasWrongClick
                      ? 'bg-slate-800/70 border-slate-600 text-slate-400'
                      : 'bg-slate-900/60 border-white/10 text-slate-100 hover:border-[#F1D6FF]'
                  : isErrorLine
                    ? 'bg-green-50 border-green-700 text-green-950'
                    : wasWrongClick
                      ? 'bg-red-50/70 border-red-300 text-red-900'
                      : 'bg-slate-50 border-brand-dark/15 text-brand-dark hover:border-[#7B287D] hover:bg-[#F1D6FF]/20'
              )}
            >
              <span
                className={cn(
                  'font-code text-xs font-black w-6 text-right shrink-0',
                  mode === 'code' ? 'text-white/40' : 'text-brand-dark/40'
                )}
              >
                {idx + 1}
              </span>
              <div className={cn('flex-1 min-w-0 text-sm', mode === 'code' ? 'font-code whitespace-pre overflow-x-auto' : 'font-bold')}>
                {mode === 'code' ? line : <RichText text={line} />}
              </div>
              {isChecking && <Loader2 className="w-4 h-4 animate-spin shrink-0" aria-hidden="true" />}
              {isErrorLine && <CheckCircle2 className="w-4 h-4 text-green-600 shrink-0" aria-label="Error line" />}
              {wasWrongClick && <XCircle className="w-4 h-4 text-red-500 shrink-0" aria-label="Not the error" />}
            </button>
          );
        })}
      </div>

      {revealedLine !== null && (
        <div
          role="status"
          className={cn(
            'mx-5 mb-5 p-4 rounded-neo-sm border-3 flex items-start gap-3 text-xs sm:text-sm font-bold',
            solved ? 'bg-green-50 border-green-700 text-green-950' : 'bg-amber-50 border-amber-700 text-amber-950'
          )}
        >
          <CheckCircle2 className="w-5 h-5 shrink-0 mt-0.5 text-green-700" aria-hidden="true" />
          <div className="space-y-1">
            <p className="text-[11px] font-black uppercase tracking-widest">
              {solved ? `✓ Spotted! Line ${revealedLine + 1} has the error.` : `Line ${revealedLine + 1} has the error.`}
            </p>
            {(explanation || data?.explanation) && (
              <div className="font-medium text-brand-dark/85">
                <RichText text={explanation || data?.explanation || ''} />
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
