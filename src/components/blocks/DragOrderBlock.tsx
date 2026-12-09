'use client';

import React, { useState } from 'react';
import { ListOrdered, CheckCircle2, XCircle, Loader2, Eye } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import ReorderableList from '@/components/ui/ReorderableList';

export interface DragOrderData {
  items?: string[];
  explanation?: string;
}

export default function DragOrderBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: DragOrderData;
}) {
  const items = Array.isArray(data?.items) ? data.items : [];
  const [order, setOrder] = useState<number[]>(() => items.map((_, i) => i));
  const [checking, setChecking] = useState(false);
  const [wrongTries, setWrongTries] = useState(0);
  const [result, setResult] = useState<{
    correct: boolean;
    explanation?: string;
    reveal?: number[];
  } | null>(null);
  const [showCorrect, setShowCorrect] = useState(false);

  const handleCheck = async () => {
    if (checking || !chapterId || !id) return;
    setChecking(true);
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: order,
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as {
        correct?: boolean;
        explanation?: string;
        reveal?: unknown;
      };
      const correct = Boolean(payload.correct);
      const reveal = Array.isArray(payload.reveal) ? (payload.reveal as number[]) : undefined;
      setResult({ correct, explanation: payload.explanation, reveal });
      if (!correct) {
        setWrongTries((n) => n + 1);
      } else {
        setShowCorrect(true);
      }
    } finally {
      setChecking(false);
    }
  };

  const positionStatus: Record<number, boolean> | undefined =
    result?.reveal && (result.correct || showCorrect)
      ? Object.fromEntries(order.map((itemIdx, pos) => [pos, itemIdx === result.reveal![pos]]))
      : undefined;

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#F1D6FF] px-5 py-3 border-b-3 border-brand-dark flex items-center gap-2">
        <ListOrdered className="w-4 h-4 text-[#7B287D] shrink-0" aria-hidden="true" />
        <span className="text-xs font-black uppercase tracking-widest text-[#330C2F]">
          <RichText text={title || 'Put Steps in Order'} />
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-5">
        <ReorderableList
          items={items}
          order={order}
          onChange={(next) => {
            setOrder(next);
            setResult(null);
          }}
          positionStatus={positionStatus}
        />

        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            onClick={() => void handleCheck()}
            disabled={checking || !chapterId || !id || items.length === 0}
            className="px-6 py-2.5 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-35 flex items-center gap-2"
          >
            {checking && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
            Check Order
          </button>

          {wrongTries >= 2 && result?.reveal && !result.correct && (
            <button
              type="button"
              onClick={() => {
                setOrder(result.reveal!);
                setShowCorrect(true);
              }}
              className="inline-flex items-center gap-1.5 text-xs font-black uppercase tracking-widest text-[#7B287D] underline underline-offset-4"
            >
              <Eye className="w-3.5 h-3.5" aria-hidden="true" /> Show correct order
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
                {result.correct ? '✓ Correct order!' : `✗ Not in the right order yet (try ${wrongTries})`}
              </p>
              {(result.correct || showCorrect) && result.explanation && (
                <div className="font-medium text-brand-dark/80">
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
