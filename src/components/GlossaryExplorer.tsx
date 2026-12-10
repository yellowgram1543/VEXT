'use client';

import React, { useState, useMemo } from 'react';
import Link from 'next/link';
import { Search, ChevronRight } from 'lucide-react';
import RichText from '@/components/RichText';
import type { CompletedGlossaryItem } from '@/lib/study-library';

export default function GlossaryExplorer({ items }: { items: CompletedGlossaryItem[] }) {
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (it) =>
        it.term.toLowerCase().includes(q) ||
        it.definition.toLowerCase().includes(q) ||
        it.chapterTitle.toLowerCase().includes(q)
    );
  }, [items, query]);

  return (
    <div className="space-y-6">
      <div className="relative">
        <Search className="w-4 h-4 text-slate-400 absolute left-4 top-1/2 -translate-y-1/2" />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search unlocked glossary terms..."
          aria-label="Search glossary terms"
          className="w-full pl-11 pr-4 py-3 bg-white border-3 border-brand-dark rounded-neo font-bold text-sm shadow-[4px_4px_0px_0px_#330C2F] focus:outline-none"
        />
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[6px_6px_0px_0px_#330C2F] space-y-2">
          <p className="text-lg font-black text-brand-dark">
            {items.length === 0 ? 'No glossary terms unlocked yet' : 'No matching terms'}
          </p>
          <p className="text-sm text-slate-600">
            {items.length === 0
              ? 'Complete a chapter to unlock its glossary terms here.'
              : 'Try a different search keyword.'}
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {filtered.map((item, idx) => (
            <div
              key={`${item.chapterId}-${item.term}-${idx}`}
              className="bg-white border-3 border-brand-dark rounded-neo p-5 shadow-[5px_5px_0px_0px_#330C2F] flex flex-col justify-between gap-3"
            >
              <div className="space-y-2">
                <div className="flex items-start justify-between gap-2">
                  <h2 className="font-heading font-black text-lg text-[#7B287D]">
                    {item.term}
                  </h2>
                  {item.latex && (
                    <span className="px-2 py-0.5 bg-[#F1D6FF]/50 border border-brand-dark/25 rounded text-xs">
                      <RichText text={`$${item.latex.replace(/^\$|\$$/g, '')}$`} />
                    </span>
                  )}
                </div>
                <div className="text-sm text-brand-dark/85 leading-relaxed">
                  <RichText text={item.definition} />
                </div>
              </div>

              <div className="pt-2 border-t border-brand-dark/10 flex items-center justify-between text-[10px] font-black uppercase text-slate-500">
                <span>{item.moduleTitle}</span>
                <Link
                  href={`/chapters/${item.chapterSlug}`}
                  className="text-[#7B287D] hover:underline flex items-center gap-0.5"
                >
                  {item.chapterTitle} <ChevronRight className="w-3 h-3" />
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
