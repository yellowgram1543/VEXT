'use client';

import React, { useState } from 'react';
import {
  BookMarked,
  Award,
  Bookmark,
  FlaskConical,
  Info,
  AlertTriangle,
  Sparkles,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export type CalloutVariant =
  | 'definition'
  | 'theorem'
  | 'lemma'
  | 'example'
  | 'note'
  | 'warning'
  | 'key-idea';

export interface CalloutData {
  variant?: CalloutVariant;
  label?: string;
  body?: string;
  proof?: string;
}

const VARIANT_STYLES: Record<
  CalloutVariant,
  {
    icon: React.FC<{ className?: string }>;
    headerBg: string;
    cardBg: string;
    accentText: string;
    defaultLabel: string;
  }
> = {
  definition: {
    icon: BookMarked,
    headerBg: 'bg-[#F1D6FF]',
    cardBg: 'bg-white',
    accentText: 'text-[#7B287D]',
    defaultLabel: 'Definition',
  },
  theorem: {
    icon: Award,
    headerBg: 'bg-[#330C2F] text-white',
    cardBg: 'bg-[#F1D6FF]/20',
    accentText: 'text-white',
    defaultLabel: 'Theorem',
  },
  lemma: {
    icon: Bookmark,
    headerBg: 'bg-[#A7C7E7]',
    cardBg: 'bg-white',
    accentText: 'text-[#330C2F]',
    defaultLabel: 'Lemma',
  },
  example: {
    icon: FlaskConical,
    headerBg: 'bg-emerald-200',
    cardBg: 'bg-emerald-50/40',
    accentText: 'text-emerald-950',
    defaultLabel: 'Example',
  },
  note: {
    icon: Info,
    headerBg: 'bg-slate-200',
    cardBg: 'bg-slate-50',
    accentText: 'text-brand-dark',
    defaultLabel: 'Note',
  },
  warning: {
    icon: AlertTriangle,
    headerBg: 'bg-amber-200',
    cardBg: 'bg-amber-50/50',
    accentText: 'text-amber-950',
    defaultLabel: 'Warning',
  },
  'key-idea': {
    icon: Sparkles,
    headerBg: 'bg-[#7B287D] text-white',
    cardBg: 'bg-[#F1D6FF]/35',
    accentText: 'text-white',
    defaultLabel: 'Key Idea',
  },
};

export default function CalloutBlock({ data }: { data?: CalloutData }) {
  const [showProof, setShowProof] = useState(false);
  const variant: CalloutVariant =
    data?.variant && data.variant in VARIANT_STYLES ? data.variant : 'note';
  const style = VARIANT_STYLES[variant];
  const Icon = style.icon;

  return (
    <div
      className={cn(
        'my-8 border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]',
        style.cardBg
      )}
    >
      <div
        className={cn(
          'px-5 py-3 border-b-3 border-brand-dark flex items-center gap-2.5',
          style.headerBg
        )}
      >
        <Icon className={cn('w-4 h-4 shrink-0', style.accentText)} aria-hidden="true" />
        <span className={cn('text-xs font-black uppercase tracking-widest', style.accentText)}>
          <RichText text={data?.label || style.defaultLabel} />
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-4">
        {data?.body ? (
          <div className="text-sm sm:text-base font-medium text-brand-dark/90 leading-relaxed">
            <RichText text={data.body} />
          </div>
        ) : (
          process.env.NODE_ENV !== 'production' && (
            <span className="font-code text-xs text-slate-400">missing: data.body</span>
          )
        )}

        {data?.proof && (
          <div className="pt-2 border-t-2 border-dashed border-brand-dark/15">
            <button
              type="button"
              onClick={() => setShowProof((v) => !v)}
              aria-expanded={showProof}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-white border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest text-brand-dark hover:bg-[#F1D6FF]/40 transition-colors"
            >
              {showProof ? (
                <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              {showProof ? 'Hide proof' : 'Show proof'}
            </button>
            {showProof && (
              <div className="mt-3 p-4 bg-white border-2 border-brand-dark/20 rounded-neo-sm text-xs sm:text-sm text-brand-dark/85 leading-relaxed">
                <RichText text={data.proof} />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
