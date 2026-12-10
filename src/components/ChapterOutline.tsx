'use client';

import React, { useEffect, useState } from 'react';
import { ListOrdered, Clock } from 'lucide-react';
import type { OutlineItem } from '@/lib/chapter-outline';
import RichText from '@/components/RichText';
import { cn } from '@/lib/utils';

export default function ChapterOutline({
  items,
  totalMinutes,
}: {
  items: OutlineItem[];
  totalMinutes: number;
}) {
  const [activeId, setActiveId] = useState<string>(items[0]?.id ?? '');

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

  return (
    <aside
      aria-label="In-chapter outline"
      className="bg-slate-50 border-2 border-brand-dark rounded-neo p-4 space-y-3"
    >
      <div className="flex items-center justify-between gap-2 pb-2 border-b border-brand-dark/15">
        <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark flex items-center gap-1.5">
          <ListOrdered className="w-3.5 h-3.5 text-[#7B287D]" /> Outline
        </span>
        <span className="text-[10px] font-mono font-bold text-slate-600 flex items-center gap-1">
          <Clock className="w-3 h-3" /> ~{minsLeft}m left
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
