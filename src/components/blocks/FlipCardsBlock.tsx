'use client';

import React, { useMemo, useState, useRef } from 'react';
import { ChevronLeft, ChevronRight, RotateCw, CheckCircle2, RefreshCw } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { applyPermutation, seededShufflePermutation } from '@/lib/block-grading';

export interface FlipCardItem {
  front: string;
  back: string;
}

export interface FlipCardsData {
  cards?: FlipCardItem[];
  shuffle?: boolean;
}

export default function FlipCardsBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: FlipCardsData;
}) {
  const orderedCards = useMemo(() => {
    const raw = Array.isArray(data?.cards) ? data.cards : [];
    if (!data?.shuffle || raw.length <= 1) return raw;
    const perm = seededShufflePermutation(raw.length, id || 'flip-cards');
    return applyPermutation(raw, perm);
  }, [data, id]);

  const [index, setIndex] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [status, setStatus] = useState<Record<number, 'got-it' | 'review'>>({});
  const touchStartX = useRef<number | null>(null);

  if (orderedCards.length === 0) {
    return process.env.NODE_ENV !== 'production' ? (
      <div className="my-4 font-code text-xs text-slate-400">missing: data.cards</div>
    ) : null;
  }

  const card = orderedCards[index];
  const gotItCount = Object.values(status).filter((v) => v === 'got-it').length;
  const reviewCount = Object.values(status).filter((v) => v === 'review').length;

  const goTo = (nextIdx: number) => {
    const bounded = Math.max(0, Math.min(orderedCards.length - 1, nextIdx));
    setIndex(bounded);
    setFlipped(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      goTo(index + 1);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      goTo(index - 1);
    } else if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      setFlipped((f) => !f);
    }
  };

  const markCard = (verdict: 'got-it' | 'review') => {
    setStatus((prev) => ({ ...prev, [index]: verdict }));
    if (verdict === 'review' && chapterId && id) {
      fetch('/api/review', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'schedule',
          chapterId,
          itemId: `${id}::${index}`,
          kind: 'flip-card',
        }),
      }).catch(() => {});
    }
    if (index < orderedCards.length - 1) {
      goTo(index + 1);
    }
  };

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#A7C7E7] px-5 py-3 border-b-3 border-brand-dark flex items-center justify-between gap-2">
        <span className="text-xs font-black uppercase tracking-widest text-brand-dark">
          <RichText text={title || 'Quick Recall Cards'} />
        </span>
        <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/70">
          Card {index + 1} / {orderedCards.length}
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-5">
        <div
          role="button"
          tabIndex={0}
          aria-pressed={flipped}
          aria-label={flipped ? 'Card back. Press Space or click to flip to front.' : 'Card front. Press Space or click to flip to back.'}
          onClick={() => setFlipped((f) => !f)}
          onKeyDown={handleKeyDown}
          onTouchStart={(e) => {
            touchStartX.current = e.touches[0]?.clientX ?? null;
          }}
          onTouchEnd={(e) => {
            if (touchStartX.current === null) return;
            const dx = (e.changedTouches[0]?.clientX ?? 0) - touchStartX.current;
            touchStartX.current = null;
            if (Math.abs(dx) > 45) {
              if (dx < 0) goTo(index + 1);
              else goTo(index - 1);
            }
          }}
          className={cn(
            'min-h-[160px] p-6 border-3 border-brand-dark rounded-neo cursor-pointer transition-all flex flex-col items-center justify-center text-center gap-3 select-none focus:outline-none focus-visible:ring-3 focus-visible:ring-[#7B287D]',
            flipped
              ? 'bg-[#F1D6FF]/50 shadow-[4px_4px_0px_0px_#7B287D]'
              : 'bg-slate-50 shadow-[4px_4px_0px_0px_#330C2F]'
          )}
        >
          <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/45 flex items-center gap-1.5">
            <RotateCw className="w-3 h-3" aria-hidden="true" />
            {flipped ? 'Answer (tap to flip back)' : 'Prompt (tap or press Space to reveal)'}
          </span>
          <div className="text-base sm:text-lg font-black text-brand-dark leading-relaxed">
            <RichText text={flipped ? card.back : card.front} />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => goTo(index - 1)}
              disabled={index === 0}
              aria-label="Previous card"
              className="p-2 bg-white border-2 border-brand-dark rounded-neo-sm disabled:opacity-30 hover:bg-slate-100 transition-colors"
            >
              <ChevronLeft className="w-4 h-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => goTo(index + 1)}
              disabled={index === orderedCards.length - 1}
              aria-label="Next card"
              className="p-2 bg-white border-2 border-brand-dark rounded-neo-sm disabled:opacity-30 hover:bg-slate-100 transition-colors"
            >
              <ChevronRight className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => markCard('review')}
              className={cn(
                'px-3 py-1.5 border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5 transition-colors',
                status[index] === 'review'
                  ? 'bg-amber-300 text-brand-dark'
                  : 'bg-white text-brand-dark/70 hover:bg-amber-50'
              )}
            >
              <RefreshCw className="w-3 h-3" aria-hidden="true" /> Review again
            </button>
            <button
              type="button"
              onClick={() => markCard('got-it')}
              className={cn(
                'px-3 py-1.5 border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5 transition-colors',
                status[index] === 'got-it'
                  ? 'bg-green-300 text-brand-dark'
                  : 'bg-white text-brand-dark/70 hover:bg-green-50'
              )}
            >
              <CheckCircle2 className="w-3 h-3" aria-hidden="true" /> Got it
            </button>
          </div>
        </div>

        {(gotItCount > 0 || reviewCount > 0) && (
          <div className="text-[11px] font-bold text-brand-dark/65 flex items-center justify-between pt-2 border-t border-brand-dark/10">
            <span>✓ Got it: {gotItCount}</span>
            <span>↻ Review again: {reviewCount}</span>
          </div>
        )}
      </div>
    </div>
  );
}
