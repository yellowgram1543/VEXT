'use client';

import React, { useState, useEffect, useRef } from 'react';
import Link from 'next/link';
import { StickyNote, X, Check, Loader2, ExternalLink } from 'lucide-react';
import RichText from '@/components/RichText';
import { cn } from '@/lib/utils';

interface ExplainBackItem {
  id: string;
  blockId: string;
  prompt: string;
  text: string;
  createdAt: string;
}

export default function NotesDrawer({
  chapterId,
  chapterTitle,
}: {
  chapterId: string;
  chapterTitle: string;
}) {
  const [open, setOpen] = useState(false);
  const [content, setContent] = useState('');
  const [explainBacks, setExplainBacks] = useState<ExplainBackItem[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [saveState, setSaveState] = useState<'idle' | 'saving' | 'saved'>('idle');
  const [tab, setTab] = useState<'write' | 'preview'>('write');
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!open || loaded) return;
    fetch(`/api/notes/${encodeURIComponent(chapterId)}`)
      .then((r) => r.json())
      .then((data) => {
        if (typeof data.content === 'string') setContent(data.content);
        if (Array.isArray(data.explainBacks)) setExplainBacks(data.explainBacks);
        setLoaded(true);
      })
      .catch(() => setLoaded(true));
  }, [open, loaded, chapterId]);

  const handleChange = (next: string) => {
    setContent(next);
    setSaveState('saving');
    if (timerRef.current) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(async () => {
      try {
        await fetch(`/api/notes/${encodeURIComponent(chapterId)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: next }),
        });
        setSaveState('saved');
      } catch {
        setSaveState('idle');
      }
    }, 550);
  };

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="fixed bottom-6 right-6 z-40 px-4 py-3 bg-[#F1D6FF] text-brand-dark border-3 border-brand-dark rounded-neo font-heading font-black text-xs uppercase tracking-widest shadow-[5px_5px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all flex items-center gap-2"
        aria-label="Open chapter notes drawer"
      >
        <StickyNote className="w-4 h-4 text-[#7B287D]" /> Notes
      </button>

      {open && (
        <div className="fixed inset-0 z-50 flex justify-end bg-brand-dark/30 backdrop-blur-[1px]">
          <div
            role="dialog"
            aria-label={`Notes for ${chapterTitle}`}
            className="w-full max-w-md bg-white border-l-3 border-brand-dark h-full flex flex-col shadow-[-8px_0px_0px_0px_#330C2F]"
          >
            {/* Header */}
            <div className="px-5 py-4 bg-[#F1D6FF] border-b-3 border-brand-dark flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
                  Chapter Notes
                </div>
                <div className="font-heading font-black text-sm text-brand-dark truncate">
                  {chapterTitle}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-mono font-bold text-slate-600 flex items-center gap-1">
                  {saveState === 'saving' && <Loader2 className="w-3 h-3 animate-spin" />}
                  {saveState === 'saved' && <Check className="w-3 h-3 text-emerald-700" />}
                  {saveState === 'saving' ? 'Saving...' : saveState === 'saved' ? 'Saved' : ''}
                </span>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  aria-label="Close notes drawer"
                  className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100"
                >
                  <X className="w-4 h-4 text-brand-dark" />
                </button>
              </div>
            </div>

            {/* Body */}
            <div className="flex-1 overflow-y-auto p-5 space-y-5">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex border-2 border-brand-dark rounded-neo overflow-hidden bg-slate-50">
                    <button
                      type="button"
                      onClick={() => setTab('write')}
                      className={cn(
                        'px-3 py-1 text-[10px] font-black uppercase',
                        tab === 'write' ? 'bg-[#7B287D] text-white' : 'text-brand-dark'
                      )}
                    >
                      Write
                    </button>
                    <button
                      type="button"
                      onClick={() => setTab('preview')}
                      className={cn(
                        'px-3 py-1 text-[10px] font-black uppercase',
                        tab === 'preview' ? 'bg-[#7B287D] text-white' : 'text-brand-dark'
                      )}
                    >
                      Preview
                    </button>
                  </div>
                  <Link
                    href="/notes"
                    className="text-[10px] font-black uppercase text-[#7B287D] hover:underline flex items-center gap-1"
                  >
                    All Notes <ExternalLink className="w-3 h-3" />
                  </Link>
                </div>

                {tab === 'write' ? (
                  <textarea
                    value={content}
                    onChange={(e) => handleChange(e.target.value)}
                    placeholder="Write your notes here (supports **bold**, `code`, and $LaTeX$)..."
                    rows={10}
                    className="w-full p-3.5 border-2 border-brand-dark rounded-neo font-mono text-xs leading-relaxed focus:outline-none focus:ring-2 focus:ring-[#7B287D]"
                  />
                ) : (
                  <div className="min-h-[220px] p-4 border-2 border-brand-dark rounded-neo bg-slate-50 text-sm">
                    {content.trim() ? (
                      <RichText text={content} />
                    ) : (
                      <span className="text-slate-400 italic text-xs">Nothing written yet.</span>
                    )}
                  </div>
                )}
              </div>

              {/* Read-only Explain-Back answers from B13 */}
              <div className="space-y-2.5 pt-3 border-t-2 border-brand-dark/15">
                <div className="text-[10px] font-black uppercase tracking-widest text-slate-500">
                  Your Explain-Back Answers ({explainBacks.length})
                </div>
                {explainBacks.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Explain-back responses you submit in this chapter will appear here automatically.
                  </p>
                ) : (
                  explainBacks.map((eb) => (
                    <div
                      key={eb.id}
                      className="p-3 bg-slate-50 border-2 border-brand-dark/25 rounded-neo space-y-1.5 text-xs"
                    >
                      <div className="font-black text-[#7B287D]">
                        <RichText text={eb.prompt} />
                      </div>
                      <p className="text-brand-dark leading-relaxed whitespace-pre-wrap">
                        {eb.text}
                      </p>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
