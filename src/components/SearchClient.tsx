'use client';

import React, { useState, useMemo } from 'react';
import Link from 'next/link';
import MiniSearch from 'minisearch';
import { Search, ChevronRight } from 'lucide-react';
import type { SearchDocument } from '@/lib/search-index';
import RichText from '@/components/RichText';
import { cn } from '@/lib/utils';

const KIND_STYLE: Record<SearchDocument['kind'], { label: string; cls: string }> = {
  chapter: { label: 'Chapter', cls: 'bg-[#7B287D] text-white' },
  block: { label: 'Section', cls: 'bg-[#A7C7E7] text-brand-dark' },
  glossary: { label: 'Glossary', cls: 'bg-[#F1D6FF] text-brand-dark' },
  summary: { label: 'Summary', cls: 'bg-emerald-100 text-emerald-900' },
};

export default function SearchClient({ documents }: { documents: SearchDocument[] }) {
  const [query, setQuery] = useState('');
  const [kindFilter, setKindFilter] = useState<SearchDocument['kind'] | 'all'>('all');

  const index = useMemo(() => {
    const ms = new MiniSearch<SearchDocument>({
      fields: ['title', 'body', 'chapterTitle', 'moduleTitle'],
      storeFields: ['title', 'body', 'kind', 'chapterTitle', 'moduleTitle', 'href'],
      searchOptions: {
        prefix: true,
        fuzzy: 0.2,
        boost: { title: 2 },
      },
    });
    ms.addAll(documents);
    return ms;
  }, [documents]);

  const results = useMemo(() => {
    const q = query.trim();
    const raw: SearchDocument[] = q
      ? (index.search(q) as unknown as SearchDocument[])
      : documents.filter((d) => d.kind === 'chapter');

    const filtered =
      kindFilter === 'all' ? raw : raw.filter((r) => r.kind === kindFilter);
    return filtered.slice(0, 40);
  }, [query, kindFilter, index, documents]);

  return (
    <div className="space-y-6">
      <div className="relative">
        <Search className="w-4 h-4 text-slate-400 absolute left-4 top-1/2 -translate-y-1/2" />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search chapters, section titles, glossary terms, summary points..."
          aria-label="Search curriculum"
          autoFocus
          className="w-full pl-11 pr-4 py-3.5 bg-white border-3 border-brand-dark rounded-neo font-bold text-sm shadow-[4px_4px_0px_0px_#330C2F] focus:outline-none"
        />
      </div>

      <div className="flex flex-wrap gap-2">
        {(['all', 'chapter', 'block', 'glossary', 'summary'] as const).map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => setKindFilter(k)}
            className={cn(
              'px-3 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo',
              kindFilter === k ? 'bg-brand-dark text-white' : 'bg-white text-brand-dark'
            )}
          >
            {k === 'all' ? 'All' : KIND_STYLE[k].label}
          </button>
        ))}
      </div>

      {results.length === 0 ? (
        <div className="bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[6px_6px_0px_0px_#330C2F]">
          <p className="font-black text-brand-dark">No results found for &quot;{query}&quot;</p>
        </div>
      ) : (
        <div className="space-y-3">
          {results.map((r) => {
            const st = KIND_STYLE[r.kind];
            return (
              <Link
                key={r.id}
                href={r.href}
                className="block bg-white border-3 border-brand-dark rounded-neo p-4 shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all"
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={cn(
                          'px-2 py-0.5 text-[9px] font-black uppercase rounded border border-brand-dark',
                          st.cls
                        )}
                      >
                        {st.label}
                      </span>
                      <span className="text-[10px] font-bold uppercase text-slate-500 truncate">
                        {r.moduleTitle} · {r.chapterTitle}
                      </span>
                    </div>
                    <div className="font-heading font-black text-base text-brand-dark">
                      <RichText text={r.title} />
                    </div>
                    {r.body && (
                      <div className="text-xs text-slate-600 line-clamp-2">
                        <RichText text={r.body} />
                      </div>
                    )}
                  </div>
                  <ChevronRight className="w-4 h-4 text-brand-dark shrink-0" />
                </div>
              </Link>
            );
          })}
        </div>
      )}
    </div>
  );
}
