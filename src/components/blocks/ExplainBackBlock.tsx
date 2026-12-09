'use client';

import React, { useState } from 'react';
import { MessageSquareText, CheckCircle2, Loader2, UserCheck } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface ExplainBackData {
  prompt?: string;
  minChars?: number;
  rubric?: string[];
}

export default function ExplainBackBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: ExplainBackData;
}) {
  const minChars = data?.minChars ?? 40;
  const rubric = Array.isArray(data?.rubric) ? data.rubric : [];

  const [text, setText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [modelAnswer, setModelAnswer] = useState<string | null>(null);
  const [checked, setChecked] = useState<boolean[]>(() => rubric.map(() => false));
  const [selfSaved, setSelfSaved] = useState(false);

  const trimmedLen = text.trim().length;
  const canSubmit = trimmedLen >= minChars && !submitting && Boolean(chapterId && id);

  const handleSubmitExplanation = async () => {
    if (!canSubmit || !chapterId || !id) return;
    setSubmitting(true);
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: { text: text.trim() },
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as { reveal?: unknown };
      setSubmitted(true);
      if (typeof payload.reveal === 'string') {
        setModelAnswer(payload.reveal);
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleSaveSelfCheck = async () => {
    if (!chapterId || !id) return;
    setSubmitting(true);
    try {
      await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: { text: text.trim(), checked },
        }),
      });
      setSelfSaved(true);
    } finally {
      setSubmitting(false);
    }
  };

  const coveredCount = checked.filter(Boolean).length;

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#F1D6FF] px-5 py-3 border-b-3 border-brand-dark flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <MessageSquareText className="w-4 h-4 text-[#7B287D] shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest text-[#330C2F]">
            <RichText text={title || 'Explain It in Your Own Words'} />
          </span>
        </div>
        <span className="text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
          Self-assessment
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-5">
        {data?.prompt ? (
          <div className="text-base font-black text-brand-dark leading-snug">
            <RichText text={data.prompt} />
          </div>
        ) : (
          process.env.NODE_ENV !== 'production' && (
            <span className="font-code text-xs text-slate-400">missing: data.prompt</span>
          )
        )}

        <div className="space-y-2">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            disabled={submitted}
            rows={4}
            placeholder={`Write at least ${minChars} characters in your own words...`}
            aria-label="Your explanation"
            className="w-full p-4 bg-slate-50 border-3 border-brand-dark rounded-neo-sm text-sm font-medium text-brand-dark focus:bg-white focus:outline-none focus:border-[#7B287D] disabled:opacity-75"
          />
          <div className="flex justify-between items-center text-[10px] font-black uppercase tracking-widest text-brand-dark/50">
            <span>
              {trimmedLen} / {minChars} min characters
            </span>
            {trimmedLen >= minChars && !submitted && (
              <span className="text-green-700">✓ Ready to compare</span>
            )}
          </div>
        </div>

        {!submitted ? (
          <button
            type="button"
            disabled={!canSubmit}
            onClick={() => void handleSubmitExplanation()}
            className="px-6 py-2.5 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-35 flex items-center gap-2"
          >
            {submitting && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
            Submit &amp; Reveal Model Answer
          </button>
        ) : (
          <div className="space-y-4">
            {modelAnswer && (
              <div className="p-4 bg-green-50 border-2 border-green-700 rounded-neo-sm space-y-1.5">
                <span className="text-[10px] font-black uppercase tracking-widest text-green-800 block">
                  Model Answer
                </span>
                <div className="text-sm font-medium text-brand-dark leading-relaxed">
                  <RichText text={modelAnswer} />
                </div>
              </div>
            )}

            {rubric.length > 0 && (
              <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo-sm space-y-3">
                <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
                  <UserCheck className="w-4 h-4" aria-hidden="true" />
                  Tick every key idea your explanation covered:
                </div>
                <div className="space-y-2">
                  {rubric.map((point, idx) => (
                    <label
                      key={idx}
                      className="flex items-start gap-3 cursor-pointer text-xs sm:text-sm font-bold text-brand-dark/85"
                    >
                      <input
                        type="checkbox"
                        checked={checked[idx] || false}
                        disabled={selfSaved}
                        onChange={(e) =>
                          setChecked((prev) =>
                            rubric.map((_, i) => (i === idx ? e.target.checked : Boolean(prev[i])))
                          )
                        }
                        className="mt-0.5 w-4 h-4 accent-[#7B287D]"
                      />
                      <span>
                        <RichText text={point} />
                      </span>
                    </label>
                  ))}
                </div>

                {!selfSaved ? (
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => void handleSaveSelfCheck()}
                    className="px-4 py-2 bg-[#330C2F] text-white border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest"
                  >
                    Save Self-Check ({coveredCount}/{rubric.length})
                  </button>
                ) : (
                  <p
                    className={cn(
                      'text-xs font-black flex items-center gap-1.5',
                      coveredCount >= rubric.length * 0.7 ? 'text-green-700' : 'text-amber-700'
                    )}
                  >
                    <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
                    Saved self-check: covered {coveredCount} of {rubric.length} points.
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
