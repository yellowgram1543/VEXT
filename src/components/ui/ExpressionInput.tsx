'use client';

import React, { useMemo } from 'react';
import { AlertCircle } from 'lucide-react';
import RichText from '@/components/RichText';
import { expressionToLatex } from '@/lib/evaluators/math';

interface ExpressionInputProps {
  value: string;
  onChange: (next: string) => void;
  variables?: string[];
  ariaLabel?: string;
  placeholder?: string;
}

export default function ExpressionInput({
  value,
  onChange,
  variables,
  ariaLabel = 'Mathematical expression',
  placeholder = 'e.g. 2*x + 3',
}: ExpressionInputProps) {
  const preview = useMemo(() => expressionToLatex(value), [value]);

  return (
    <div className="space-y-2.5 flex-1">
      <div className="flex flex-col gap-1.5">
        <input
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          aria-label={ariaLabel}
          className="w-full px-4 py-3 border-3 border-brand-dark rounded-neo font-mono font-bold text-sm shadow-[4px_4px_0px_0px_#330C2F] focus:outline-none bg-white"
        />
        {variables && variables.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-bold text-slate-600">
            <span className="uppercase tracking-wider">Variables:</span>
            {variables.map((v) => (
              <code
                key={v}
                className="px-1.5 py-0.5 bg-[#F1D6FF] border border-brand-dark/30 rounded text-brand-dark font-mono"
              >
                {v}
              </code>
            ))}
          </div>
        )}
      </div>

      {/* Live KaTeX Preview */}
      {value.trim().length > 0 && (
        <div className="p-3 bg-slate-50 border-2 border-brand-dark/25 rounded-neo min-h-[46px] flex items-center justify-between gap-2">
          <span className="text-[10px] font-black uppercase tracking-wider text-slate-500 shrink-0">
            Preview
          </span>
          {preview.ok ? (
            <div className="text-base text-brand-dark overflow-x-auto">
              <RichText text={`$${preview.tex}$`} />
            </div>
          ) : (
            <div className="flex items-center gap-1.5 text-xs font-bold text-amber-800">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              <span>{preview.error}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
