'use client';

import React from 'react';
import { CheckCircle2, Sigma } from 'lucide-react';
import RichText from '@/components/RichText';

export interface SummaryData {
  points?: string[];
  formulas?: string[];
}

export default function SummaryBlock({
  title,
  data,
}: {
  title?: string;
  data?: SummaryData;
}) {
  const points = Array.isArray(data?.points) ? data.points : [];
  const formulas = Array.isArray(data?.formulas) ? data.formulas : [];

  return (
    <div className="my-8 bg-[#F1D6FF]/35 border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#330C2F] text-white px-5 py-3 border-b-3 border-brand-dark flex items-center gap-2.5">
        <CheckCircle2 className="w-4 h-4 text-[#A7C7E7] shrink-0" aria-hidden="true" />
        <span className="text-xs font-black uppercase tracking-widest">
          <RichText text={title || 'Key Takeaways'} />
        </span>
      </div>

      <div className="p-5 sm:p-6 space-y-5">
        {points.length > 0 ? (
          <ul className="space-y-3">
            {points.map((pt, idx) => (
              <li key={idx} className="flex items-start gap-3 text-sm font-bold text-brand-dark">
                <span className="w-5 h-5 rounded-full bg-[#7B287D] text-white text-[10px] font-black flex items-center justify-center shrink-0 mt-0.5">
                  ✓
                </span>
                <div className="min-w-0 leading-relaxed">
                  <RichText text={pt} />
                </div>
              </li>
            ))}
          </ul>
        ) : (
          process.env.NODE_ENV !== 'production' && (
            <span className="font-code text-xs text-slate-400">missing: data.points</span>
          )
        )}

        {formulas.length > 0 && (
          <div className="pt-4 border-t-2 border-dashed border-brand-dark/20 space-y-3">
            <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
              <Sigma className="w-3.5 h-3.5" aria-hidden="true" />
              Key Formulas
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {formulas.map((f, idx) => (
                <div
                  key={idx}
                  className="bg-white border-2 border-brand-dark rounded-neo-sm px-4 py-2 text-center shadow-[3px_3px_0px_0px_#330C2F]"
                >
                  <RichText text={f} block className="my-1" />
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
