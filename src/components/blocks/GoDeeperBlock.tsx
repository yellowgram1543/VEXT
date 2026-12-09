'use client';

import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Layers } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface GoDeeperData {
  level?: 'optional' | 'advanced';
  blocks?: unknown[];
}

export default function GoDeeperBlock({
  title,
  content,
  data,
  renderNestedBlock,
}: {
  title?: string;
  content?: string;
  data?: GoDeeperData;
  renderNestedBlock?: (block: unknown, idx: number) => React.ReactNode;
}) {
  const [expanded, setExpanded] = useState(false);
  const level = data?.level === 'advanced' ? 'advanced' : 'optional';
  const nestedBlocks = Array.isArray(data?.blocks) ? data.blocks : [];

  return (
    <div className="my-8 border-3 border-brand-dark rounded-neo bg-white overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="w-full px-5 py-4 bg-slate-50 hover:bg-[#F1D6FF]/30 transition-colors flex items-center justify-between gap-3 text-left"
      >
        <div className="flex items-center gap-3 min-w-0">
          <Layers className="w-4 h-4 text-[#7B287D] shrink-0" aria-hidden="true" />
          <span className="font-heading font-black text-sm sm:text-base text-brand-dark truncate">
            <RichText text={title || 'Go Deeper'} />
          </span>
          <span
            className={cn(
              'px-2 py-0.5 rounded-full border-2 border-brand-dark text-[9px] font-black uppercase tracking-widest shrink-0',
              level === 'advanced'
                ? 'bg-[#330C2F] text-white'
                : 'bg-[#A7C7E7] text-brand-dark'
            )}
          >
            {level}
          </span>
        </div>
        {expanded ? (
          <ChevronUp className="w-5 h-5 text-brand-dark shrink-0" aria-hidden="true" />
        ) : (
          <ChevronDown className="w-5 h-5 text-brand-dark shrink-0" aria-hidden="true" />
        )}
      </button>

      {expanded && (
        <div className="p-5 sm:p-6 border-t-3 border-brand-dark space-y-4 bg-white">
          {content && (
            <div className="text-sm font-medium text-brand-dark/85 leading-relaxed">
              <RichText text={content} />
            </div>
          )}
          {nestedBlocks.length > 0 && renderNestedBlock && (
            <div className="space-y-4">
              {nestedBlocks.map((nested, idx) => renderNestedBlock(nested, idx))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
