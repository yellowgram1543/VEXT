'use client';

import React, { useEffect, useState } from 'react';
import { ListOrdered, Clock, ChevronDown } from 'lucide-react';
import type { OutlineItem } from '@/lib/chapter-outline';
import RichText from '@/components/RichText';
import { cn } from '@/lib/utils';

export default function ChapterOutline({
  items,
  totalMinutes,
  mode = 'rail',
}: {
  items: OutlineItem[];
  totalMinutes: number;
  mode?: 'rail' | 'dropdown';
}) {
  const [activeId, setActiveId] = useState<string>(items[0]?.id ?? '');
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (items.length === 0) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting && entry.target.id) {
            setActiveId(entry.target.id);
          }
        }
      },
      { rootMargin: '-20% 0px -65% 0px', threshold: 0 }
    );

    for (const item of items) {
      const el = document.getElementById(item.id);
      if (el) observer.observe(el);
    }

    return () => observer.disconnect();
  }, [items]);

  if (items.length === 0) return null;

  const activeItem = items.find((i) => i.id === activeId) ?? items[0];
  const minsLeft = activeItem?.minutesAfter ?? totalMinutes;

  if (mode === 'dropdown') {
    return (
      <div className="relative">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className="w-full min-h-[44px] flex items-center justify-between gap-3 px-4 py-2.5 bg-slate-50 border-2 border-brand-dark rounded-neo text-xs font-black text-brand-dark hover:bg-white transition-colors"
        >
          <span className="flex items-center gap-2">
            <ListOrdered className="w-4 h-4 text-[#7B287D]" />
            <span>On this page</span>
          </span>
          <span className="flex items-center gap-2 text-slate-600 font-mono">
            <Clock className="w-3.5 h-3.5" /> ~{minsLeft} min reading left
            <ChevronDown className={cn('w-4 h-4 transition-transform', open && 'rotate-180')} />
          </span>
        </button>

        {open && (
          <nav
            aria-label="In-chapter outline"
            className="mt-2 bg-white border-2 border-brand-dark rounded-neo p-2 space-y-1 shadow-[4px_4px_0px_0px_#330C2F]"
          >
            {items.map((item) => {
              const isActive = item.id === activeId;
              return (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  onClick={() => {
                    setActiveId(item.id);
                    setOpen(false);
                  }}
                  className={cn(
                    'block px-3 py-2 rounded text-xs transition-colors leading-snug',
                    isActive
                      ? 'bg-[#F1D6FF] text-brand-dark font-black border-l-3 border-[#7B287D]'
                      : 'text-slate-700 hover:bg-slate-50 hover:text-brand-dark font-medium'
                  )}
                >
                  <RichText text={item.label} />
                </a>
              );
            })}
          </nav>
        )}
      </div>
    );
  }

  return (
    <aside
      aria-label="In-chapter outline"
      className="bg-slate-50 border-2 border-brand-dark rounded-neo p-4 space-y-3"
    >
      <div className="flex items-center justify-between gap-2 pb-2 border-b border-brand-dark/15">
        <span className="text-xs font-black uppercase tracking-[0.12em] text-brand-dark flex items-center gap-1.5">
          <ListOrdered className="w-3.5 h-3.5 text-[#7B287D]" /> Outline
        </span>
        <span className="text-xs font-mono font-bold text-slate-600 flex items-center gap-1">
          <Clock className="w-3 h-3" /> ~{minsLeft} min reading left
        </span>
      </div>

      <nav className="space-y-1 max-h-[60vh] overflow-y-auto pr-1">
        {items.map((item) => {
          const isActive = item.id === activeId;
          return (
            <a
              key={item.id}
              href={`#${item.id}`}
              onClick={() => setActiveId(item.id)}
              className={cn(
                'block px-2.5 py-1.5 rounded text-xs transition-colors leading-snug',
                isActive
                  ? 'bg-[#F1D6FF] text-brand-dark font-black border-l-3 border-[#7B287D]'
                  : 'text-slate-600 hover:bg-white hover:text-brand-dark font-medium'
              )}
            >
              <RichText text={item.label} />
            </a>
          );
        })}
      </nav>
    </aside>
  );
}
