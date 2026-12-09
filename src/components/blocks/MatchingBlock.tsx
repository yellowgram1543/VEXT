'use client';

import React, { useState } from 'react';
import { Link2, CheckCircle2, XCircle, Loader2, Eye, RotateCcw } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface MatchingData {
  left?: string[];
  right?: string[];
  explanation?: string;
}

const PAIR_COLORS = [
  'bg-[#7B287D] text-white',
  'bg-[#0077B6] text-white',
  'bg-[#E07A5F] text-white',
  'bg-emerald-700 text-white',
  'bg-amber-600 text-white',
  'bg-[#330C2F] text-white',
];

export default function MatchingBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: MatchingData;
}) {
  const left = Array.isArray(data?.left) ? data.left : [];
  const right = Array.isArray(data?.right) ? data.right : [];

  const [activeLeft, setActiveLeft] = useState<number | null>(null);
  // Map leftIdx -> rightIdx
  const [pairs, setPairs] = useState<Record<number, number>>({});
  const [checking, setChecking] = useState(false);
  const [wrongTries, setWrongTries] = useState(0);
  const [result, setResult] = useState<{
    correct: boolean;
    explanation?: string;
    reveal?: Array<[number, number]>;
  } | null>(null);
  const [showMatches, setShowMatches] = useState(false);

  const handleSelectLeft = (lIdx: number) => {
    setResult(null);
    setActiveLeft((cur) => (cur === lIdx ? null : lIdx));
  };

  const handleSelectRight = (rIdx: number) => {
    if (activeLeft === null) return;
    setResult(null);
    setPairs((prev) => {
      const next: Record<number, number> = {};
      for (const [k, v] of Object.entries(prev)) {
        const lk = Number(k);
        if (v !== rIdx && lk !== activeLeft) {
          next[lk] = v;
        }
      }
      next[activeLeft] = rIdx;
      return next;
    });
    setActiveLeft(null);
  };

  const handleClear = () => {
    setPairs({});
    setActiveLeft(null);
    setResult(null);
    setShowMatches(false);
  };

  const allPaired = left.length > 0 && Object.keys(pairs).length === left.length;

  const handleCheck = async () => {
    if (!allPaired || checking || !chapterId || !id) return;
    setChecking(true);
    try {
      const pairList: Array<[number, number]> = Object.entries(pairs).map(([l, r]) => [
        Number(l),
        r,
      ]);
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: pairList,
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as {
        correct?: boolean;
        explanation?: string;
        reveal?: unknown;
      };
      const correct = Boolean(payload.correct);
      const reveal = Array.isArray(payload.reveal)
        ? (payload.reveal as Array<[number, number]>)
        : undefined;
      setResult({ correct, explanation: payload.explanation, reveal });
      if (!correct) {
        setWrongTries((n) => n + 1);
      } else {
        setShowMatches(true);
      }
    } finally {
      setChecking(false);
    }
  };

  const revealedMap = new Map<number, number>(
    result?.reveal ? result.reveal.map(([l, r]) => [l, r]) : []
  );

  // Reverse lookup rightIdx -> leftIdx
  const rightToLeft = new Map<number, number>();
  for (const [lStr, rIdx] of Object.entries(pairs)) {
    rightToLeft.set(rIdx, Number(lStr));
  }

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#A7C7E7] px-5 py-3 border-b-3 border-brand-dark flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Link2 className="w-4 h-4 text-brand-dark shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest text-brand-dark">
            <RichText text={title || 'Match the Pairs'} />
          </span>
        </div>
        <button
          type="button"
          onClick={handleClear}
          className="px-2.5 py-1 bg-white/80 hover:bg-white border-2 border-brand-dark rounded text-[10px] font-black uppercase tracking-widest flex items-center gap-1"
        >
          <RotateCcw className="w-3 h-3" aria-hidden="true" /> Clear
        </button>
      </div>

      <div className="p-5 sm:p-6 space-y-5">
        <p className="text-[10px] font-black uppercase tracking-widest text-brand-dark/50">
          Select an item on the left, then tap its matching item on the right
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Left column */}
          <div className="space-y-2.5">
            {left.map((item, lIdx) => {
              const pairedR = pairs[lIdx];
              const isSelected = activeLeft === lIdx;
              const expectedR = revealedMap.get(lIdx);
              const pairCorrect =
                result?.reveal && (result.correct || showMatches)
                  ? pairedR === expectedR
                  : undefined;

              return (
                <button
                  key={lIdx}
                  type="button"
                  onClick={() => handleSelectLeft(lIdx)}
                  aria-pressed={isSelected}
                  className={cn(
                    'w-full p-3.5 text-left border-3 rounded-neo-sm font-bold text-sm transition-all flex items-center gap-3',
                    pairCorrect === true
                      ? 'bg-green-50 border-green-700'
                      : pairCorrect === false
                        ? 'bg-red-50 border-red-600'
                        : isSelected
                          ? 'bg-[#F1D6FF] border-[#7B287D] shadow-[3px_3px_0px_0px_#7B287D]'
                          : 'bg-white border-brand-dark shadow-[3px_3px_0px_0px_#330C2F] hover:bg-slate-50'
                  )}
                >
                  <span
                    className={cn(
                      'w-6 h-6 rounded-full text-[11px] font-black flex items-center justify-center shrink-0',
                      pairedR !== undefined
                        ? PAIR_COLORS[lIdx % PAIR_COLORS.length]
                        : 'bg-slate-200 text-brand-dark'
                    )}
                  >
                    {lIdx + 1}
                  </span>
                  <div className="flex-1 min-w-0">
                    <RichText text={item} />
                  </div>
                  {pairCorrect === true && (
                    <CheckCircle2 className="w-4 h-4 text-green-700 shrink-0" aria-label="Matched correctly" />
                  )}
                  {pairCorrect === false && (
                    <XCircle className="w-4 h-4 text-red-600 shrink-0" aria-label="Wrong match" />
                  )}
                </button>
              );
            })}
          </div>

          {/* Right column */}
          <div className="space-y-2.5">
            {right.map((item, rIdx) => {
              const pairedL = rightToLeft.get(rIdx);
              const canPick = activeLeft !== null;

              return (
                <button
                  key={rIdx}
                  type="button"
                  onClick={() => handleSelectRight(rIdx)}
                  className={cn(
                    'w-full p-3.5 text-left border-3 rounded-neo-sm font-bold text-sm transition-all flex items-center gap-3',
                    pairedL !== undefined
                      ? 'bg-slate-50 border-brand-dark'
                      : canPick
                        ? 'bg-[#F1D6FF]/20 border-[#7B287D] hover:bg-[#F1D6FF]/45 cursor-pointer'
                        : 'bg-white border-brand-dark/30 text-brand-dark/80'
                  )}
                >
                  <span
                    className={cn(
                      'w-6 h-6 rounded-full text-[11px] font-black flex items-center justify-center shrink-0',
                      pairedL !== undefined
                        ? PAIR_COLORS[pairedL % PAIR_COLORS.length]
                        : 'bg-slate-100 border border-brand-dark/20 text-brand-dark/40'
                    )}
                  >
                    {pairedL !== undefined ? pairedL + 1 : '?'}
                  </span>
                  <div className="flex-1 min-w-0">
                    <RichText text={item} />
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            disabled={!allPaired || checking || !chapterId || !id}
            onClick={() => void handleCheck()}
            className="px-6 py-2.5 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-35 flex items-center gap-2"
          >
            {checking && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
            Check Matches
          </button>

          {wrongTries >= 2 && result?.reveal && !result.correct && (
            <button
              type="button"
              onClick={() => {
                const solvedPairs: Record<number, number> = {};
                for (const [l, r] of result.reveal!) solvedPairs[l] = r;
                setPairs(solvedPairs);
                setShowMatches(true);
              }}
              className="inline-flex items-center gap-1.5 text-xs font-black uppercase tracking-widest text-[#7B287D] underline underline-offset-4"
            >
              <Eye className="w-3.5 h-3.5" aria-hidden="true" /> Show correct matches
            </button>
          )}
        </div>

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
            <div className="space-y-1">
              <p className="text-[11px] font-black uppercase tracking-widest">
                {result.correct ? '✓ All pairs matched!' : `✗ Some pairs need another look (try ${wrongTries})`}
              </p>
              {(result.correct || showMatches) && (result.explanation || data?.explanation) && (
                <div className="font-medium text-brand-dark/80">
                  <RichText text={result.explanation || data?.explanation || ''} />
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
