'use client';

import React, { useState } from 'react';
import { cn } from '@/lib/utils';
import {
  BrainCircuit,
  Lightbulb,
  AlertTriangle,
  HelpCircle,
  BookOpen,
  ChevronRight,
  MessageSquare,
  Globe,
  Zap,
  Target,
  CheckCircle2,
} from 'lucide-react';
import { PortableText } from '@portabletext/react';
import type { PortableTextBlock } from '@portabletext/types';
import RichText from '../RichText';
import Visualizer from '../visualizers';
import type { BlockType } from '@/content/registry-keys';
import CalloutBlock, { type CalloutData } from './CalloutBlock';
import FigureBlock, { type FigureData } from './FigureBlock';
import GoDeeperBlock, { type GoDeeperData } from './GoDeeperBlock';
import SummaryBlock, { type SummaryData } from './SummaryBlock';
import QuickCheckBlock, { type QuickCheckData } from './QuickCheckBlock';
import RunnableCodeBlock, { type RunnableCodeData } from './RunnableCodeBlock';
import NotebookCodeBlock, { type NotebookCodeData } from './NotebookCodeBlock';
import FillStepBlock, { type FillStepData } from './FillStepBlock';
import SpotTheErrorBlock, { type SpotTheErrorData } from './SpotTheErrorBlock';
import FlipCardsBlock, { type FlipCardsData } from './FlipCardsBlock';
import DragOrderBlock, { type DragOrderData } from './DragOrderBlock';
import MatchingBlock, { type MatchingData } from './MatchingBlock';
import CodeTraceBlock, { type CodeTraceData } from './CodeTraceBlock';
import ExplainBackBlock, { type ExplainBackData } from './ExplainBackBlock';
import { getBlockWidthClass } from './layout';

/**
 * THE BLOCK REGISTRY
 * Implementation of the "Modular Teaching Toolkit"
 */

export interface FormulaSymbol {
  symbol: string;
  meaning: string;
}

export interface WorkedExampleStep {
  label?: string;
  content?: string;
}

export interface BlockProps {
  id?: string;
  chapterId?: string;
  title?: string;
  content?: unknown;
  data?: Record<string, unknown> | WorkedExampleStep[] | unknown;
  meta?: {
    anchor?: string;
    misconception?: string;
    correction?: string;
    scenario?: string;
    insight?: string;
  };
  steps?: WorkedExampleStep[];
  type?: string;
  anchor?: string;
  misconception?: string;
  correction?: string;
  question?: string;
  hint?: string;
  insight?: string;
  formula?: string;
  symbols?: FormulaSymbol[];
  explanation?: string;
  answer?: string;
  options?: string[];
  counter?: string;
  items?: unknown[][];
  headers?: string[];
  intuition?: string;
  itemA?: unknown;
  itemB?: unknown;
}

const IS_DEV = process.env.NODE_ENV !== 'production';

function MissingFieldNote({ field }: { field: string }) {
  if (!IS_DEV) return null;
  return (
    <span className="inline-block font-code text-xs text-slate-400 bg-slate-100 border border-slate-200 px-2 py-0.5 rounded">
      missing: {field}
    </span>
  );
}

function asString(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

const MentalModelBlock = ({ anchor, content }: BlockProps) => (
  <div className="bg-[#330C2F] text-white p-4 sm:p-6 rounded-neo shadow-[4px_4px_0px_0px_#7B287D] border-3 border-brand-dark">
    <div className="flex items-center gap-3 mb-3">
      <BrainCircuit className="w-5 h-5 text-[#F1D6FF]" aria-hidden="true" />
      <span className="text-xs font-black uppercase tracking-[0.12em] text-[#F1D6FF]/80">
        Mental Model Anchor
      </span>
    </div>
    {anchor ? (
      <h3 className="text-[22px] leading-snug font-heading font-black mb-3 italic">
        &quot;<RichText text={anchor} />&quot;
      </h3>
    ) : (
      <div className="mb-3">
        <MissingFieldNote field="meta.anchor" />
      </div>
    )}
    <div className="text-[15px] font-medium text-white/85 leading-relaxed">
      {asString(content) ? (
        <RichText text={asString(content)} />
      ) : (
        <MissingFieldNote field="content" />
      )}
    </div>
  </div>
);

const PitfallBlock = ({ misconception, correction }: BlockProps) => (
  <div className="bg-orange-50 border-3 border-brand-dark p-4 sm:p-6 rounded-neo shadow-[4px_4px_0px_0px_#330C2F] relative overflow-hidden">
    <div className="space-y-4">
      <div className="space-y-1">
        <span className="text-xs font-black uppercase tracking-[0.12em] text-orange-700">
          Common Pitfall
        </span>
        <div className="text-base font-bold text-orange-950 line-through decoration-2 opacity-70">
          {misconception ? (
            <RichText text={misconception} />
          ) : (
            <MissingFieldNote field="meta.misconception" />
          )}
        </div>
      </div>
      <div className="flex items-start gap-3 bg-white/85 px-4 py-3 rounded-neo-sm border-l-3 border-green-600">
        <ChevronRight className="w-4 h-4 text-green-700 mt-1 shrink-0" aria-hidden="true" />
        <div>
          <span className="text-xs font-black uppercase tracking-[0.12em] text-green-700">
            The Correction
          </span>
          <div className="text-base font-bold text-brand-dark mt-0.5">
            {correction ? (
              <RichText text={correction} />
            ) : (
              <MissingFieldNote field="meta.correction" />
            )}
          </div>
        </div>
      </div>
    </div>
  </div>
);

const AnalogyBlock = ({ title, content }: BlockProps) => (
  <div className="bg-[#F1D6FF] border-3 border-brand-dark p-4 sm:p-6 rounded-neo shadow-[4px_4px_0px_0px_#330C2F]">
    <div className="flex items-center gap-2.5 mb-3">
      <Lightbulb className="w-5 h-5 text-[#7B287D]" aria-hidden="true" />
      <h4 className="text-xs font-black uppercase tracking-[0.12em] text-[#7B287D]">
        <RichText text={title || 'The Analogy'} />
      </h4>
    </div>
    <div className="prose-reading italic pl-4 sm:pl-6 border-l-3 border-[#7B287D]/30">
      {asString(content) ? (
        <RichText text={asString(content)} />
      ) : (
        <MissingFieldNote field="content" />
      )}
    </div>
  </div>
);

const SocraticBlock = ({ id, question, hint }: BlockProps) => {
  const [thoughts, setThoughts] = useState('');
  const [revealed, setRevealed] = useState(false);

  return (
    <div className="bg-white border-3 border-brand-dark p-4 sm:p-6 rounded-neo shadow-[4px_4px_0px_0px_#330C2F]">
      <div className="flex items-start gap-3 sm:gap-4">
        <div className="p-2 bg-[#F1D6FF]/40 rounded-lg shrink-0">
          <HelpCircle className="w-5 h-5 text-[#7B287D]" aria-hidden="true" />
        </div>
        <div className="space-y-4 flex-1 min-w-0">
          <div className="text-[17px] font-bold text-brand-dark leading-snug">
            {question ? <RichText text={question} /> : <MissingFieldNote field="content" />}
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor={`socratic-thoughts-${id || 'prompt'}`}
              className="block text-xs font-black uppercase tracking-[0.12em] text-brand-dark/55"
            >
              Your thoughts (optional)
            </label>
            <textarea
              id={`socratic-thoughts-${id || 'prompt'}`}
              value={thoughts}
              onChange={(e) => setThoughts(e.target.value)}
              placeholder="Jot down your intuition before checking the insight..."
              rows={2}
              className="w-full p-3 bg-slate-50 border border-brand-dark/20 rounded-neo-sm font-medium text-sm text-brand-dark outline-none focus:border-[#7B287D] focus:bg-white transition-colors"
            />
          </div>

          {hint && (
            <div className="space-y-3">
              <button
                type="button"
                onClick={() => setRevealed((v) => !v)}
                aria-expanded={revealed}
                className="min-h-[40px] px-4 py-2 bg-[#F1D6FF]/50 hover:bg-[#F1D6FF] text-brand-dark border-2 border-brand-dark rounded-neo-sm font-black uppercase text-xs tracking-[0.12em] transition-colors"
              >
                {revealed ? 'Hide insight' : 'Reveal insight'}
              </button>
              {revealed && (
                <div className="text-sm font-medium text-[#330C2F] bg-[#F1D6FF]/30 p-4 rounded-neo-sm border-l-3 border-[#7B287D] animate-in fade-in duration-200">
                  <RichText text={hint} />
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

const WorkedExampleBlock = ({ title, content, question, steps, insight }: BlockProps) => {
  const stepList = Array.isArray(steps) ? steps : [];
  const totalSteps = stepList.length;
  const [visibleCount, setVisibleCount] = useState(1);

  const clampedVisible = totalSteps > 0 ? Math.min(visibleCount, totalSteps) : 0;
  const allRevealed = totalSteps === 0 || clampedVisible >= totalSteps;
  const prompt = asString(content) || question || '';

  return (
    <div className="bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[4px_4px_0px_0px_#330C2F]">
      <div className="bg-[#A7C7E7] px-4 sm:px-6 py-3 border-b-3 border-brand-dark flex flex-wrap justify-between items-center gap-2">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-brand-dark shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-[0.12em]">
            <RichText text={title || 'Worked Example'} />
          </span>
        </div>
        {totalSteps > 1 && (
          <span className="text-xs font-black uppercase tracking-[0.12em] text-brand-dark/75">
            Step {clampedVisible} of {totalSteps}
          </span>
        )}
      </div>

      <div className="p-4 sm:p-6 space-y-5">
        {prompt && (
          <div className="bg-[#F1D6FF]/25 border-2 border-brand-dark/15 rounded-neo-sm px-4 py-3 text-sm sm:text-base font-semibold text-brand-dark leading-relaxed">
            <RichText text={prompt} />
          </div>
        )}
        {totalSteps === 0 ? (
          <MissingFieldNote field="data (steps)" />
        ) : (
          <>
            <div className="space-y-4">
              {stepList.slice(0, clampedVisible).map((step, i) => (
                <div key={i} className="flex gap-3 sm:gap-4 group animate-in fade-in duration-200">
                  <div className="flex flex-col items-center">
                    <div className="w-6 h-6 rounded-full bg-[#A7C7E7]/60 flex items-center justify-center text-xs font-black text-brand-dark shrink-0">
                      {i + 1}
                    </div>
                    {i < clampedVisible - 1 && (
                      <div className="w-0.5 flex-1 bg-brand-dark/15 my-1" />
                    )}
                  </div>
                  <div className="pb-2 min-w-0 flex-1 bg-slate-50/70 rounded-neo-sm px-3.5 py-2.5 border-l-3 border-[#7B287D]/30">
                    {step.label && (
                      <h5 className="text-xs font-black uppercase tracking-[0.12em] text-brand-dark/60 mb-1">
                        <RichText text={step.label} />
                      </h5>
                    )}
                    <div className="text-base font-medium text-brand-dark/90">
                      <RichText text={step.content || ''} />
                    </div>
                  </div>
                </div>
              ))}
            </div>

            {!allRevealed && (
              <div className="flex flex-wrap items-center gap-4 pt-2">
                <button
                  type="button"
                  onClick={() => setVisibleCount((c) => Math.min(totalSteps, c + 1))}
                  className="px-5 py-2.5 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all"
                >
                  Next step ({clampedVisible + 1}/{totalSteps})
                </button>
                <button
                  type="button"
                  onClick={() => setVisibleCount(totalSteps)}
                  className="text-xs font-black uppercase tracking-widest text-brand-dark/50 hover:text-[#7B287D] underline underline-offset-4 transition-colors"
                >
                  Show all
                </button>
              </div>
            )}
          </>
        )}

        {insight && allRevealed && (
          <div className="mt-4 pt-4 border-t-2 border-dashed border-brand-dark/15 flex items-start gap-3 animate-in fade-in duration-200">
            <MessageSquare className="w-4 h-4 text-[#7B287D] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="text-xs font-black text-[#7B287D] tracking-tight">
              <RichText text={insight} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

const StoryBlock = ({ title, content, type }: BlockProps) => (
  <div
    className={cn(
      'p-4 sm:p-6 rounded-neo border-3 border-brand-dark shadow-[4px_4px_0px_0px_#330C2F]',
      type === 'case-study' ? 'bg-emerald-50' : 'bg-amber-50'
    )}
  >
    <div className="flex items-center gap-3 mb-3">
      <div
        className={cn(
          'p-2 rounded-lg',
          type === 'case-study' ? 'bg-emerald-200' : 'bg-amber-200'
        )}
      >
        <Globe className="w-4 h-4 text-brand-dark" aria-hidden="true" />
      </div>
      <span className="text-xs font-black uppercase tracking-[0.12em] text-brand-dark/70">
        {type === 'case-study' ? 'Real-World Case Study' : 'Historical Context'}
      </span>
    </div>
    {title && (
      <h3 className="text-[22px] leading-snug font-heading font-black mb-3">
        <RichText text={title} />
      </h3>
    )}
    <div className="prose-reading">
      {asString(content) ? (
        <RichText text={asString(content)} />
      ) : (
        <MissingFieldNote field="content" />
      )}
    </div>
  </div>
);

const ThinkAloudBlock = ({ content }: BlockProps) => (
  <div className="pl-4 sm:pl-5 border-l-3 border-[#7B287D]/40 py-1">
    <span className="text-xs font-black uppercase text-[#7B287D] tracking-[0.12em] block mb-1.5">
      Expert Thought Loop
    </span>
    <div className="prose-reading">
      {asString(content) ? (
        <RichText text={asString(content)} />
      ) : (
        <MissingFieldNote field="content" />
      )}
    </div>
  </div>
);

const CounterExampleBlock = ({ misconception, correction, title, content }: BlockProps) => (
  <div className="bg-slate-900 text-white p-4 sm:p-6 rounded-neo border-3 border-brand-dark border-t-8 border-t-red-500 shadow-[4px_4px_0px_0px_#330C2F]">
    <div className="flex items-center gap-2 mb-3 text-red-400">
      <AlertTriangle className="w-5 h-5" aria-hidden="true" />
      <span className="text-xs font-black uppercase tracking-[0.12em]">
        The Counter-Intuition
      </span>
    </div>
    <div className="space-y-4">
      {(misconception || title) && (
        <div className="opacity-60 line-through text-base italic">
          <RichText text={misconception || title || ''} />
        </div>
      )}
      <div className="text-base font-bold text-white bg-white/10 p-4 rounded border-l-4 border-green-400">
        {correction || asString(content) ? (
          <>
            &quot;<RichText text={correction || asString(content)} />&quot;
          </>
        ) : (
          <MissingFieldNote field="meta.correction" />
        )}
      </div>
    </div>
  </div>
);

function formatSymbolLatex(sym: string): string {
  const trimmed = sym.trim();
  if (!trimmed) return '';
  if (trimmed.startsWith('$')) return trimmed;
  return `$${trimmed}$`;
}

const FormulaIntuitionBlock = ({ formula, symbols, explanation, intuition }: BlockProps) => (
  <div className="bg-white border-3 border-brand-dark p-4 sm:p-6 rounded-neo shadow-[4px_4px_0px_0px_#330C2F] space-y-4">
    <div className="bg-slate-50 p-4 sm:p-5 rounded-neo-sm text-center">
      {formula ? (
        <div className="text-xl sm:text-2xl mb-3">
          <RichText text={formula} block />
        </div>
      ) : (
        <div className="mb-3">
          <MissingFieldNote field="data.formula" />
        </div>
      )}
      {symbols && symbols.length > 0 && (
        <dl className="mt-4 mb-4 pt-4 border-t border-brand-dark/15 grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left max-w-2xl mx-auto">
          {symbols.map((item, idx) => (
            <div
              key={idx}
              className="flex items-baseline gap-2.5 bg-white rounded-neo-sm px-3 py-2"
            >
              <dt className="shrink-0 font-black text-sm text-[#7B287D]">
                <RichText text={formatSymbolLatex(item.symbol)} />
              </dt>
              <dd className="text-sm font-medium text-brand-dark/85 leading-snug">
                <RichText text={item.meaning} />
              </dd>
            </div>
          ))}
        </dl>
      )}
      {explanation && (
        <div className="text-xs font-bold uppercase tracking-[0.12em] text-brand-dark/60 pt-2">
          <RichText text={explanation} />
        </div>
      )}
    </div>
    {intuition && (
      <div className="bg-[#E0FAFF]/70 px-4 py-3 rounded-neo-sm border-l-3 border-[#0077B6] flex items-start gap-3">
        <Zap className="w-4 h-4 text-[#0077B6] shrink-0 mt-0.5" aria-hidden="true" />
        <div className="text-sm font-medium text-[#005582] leading-relaxed">
          <span className="font-black uppercase text-xs tracking-[0.12em] mr-2">Intuition:</span>
          <RichText text={intuition} />
        </div>
      </div>
    )}
  </div>
);

const PredictionBlock = ({
  id,
  chapterId,
  question,
  answer,
  explanation,
  options,
}: BlockProps) => {
  const [isRevealed, setIsRevealed] = useState(false);
  const [prediction, setPrediction] = useState('');
  const [selectedOption, setSelectedOption] = useState<number | null>(null);

  const hasOptions = Array.isArray(options) && options.length > 0;
  const canReveal = hasOptions ? selectedOption !== null : prediction.trim().length >= 3;

  const handleReveal = () => {
    if (!canReveal) return;
    setIsRevealed(true);

    // Record prediction as a non-gating block Submission when inside a real chapter
    if (chapterId && id) {
      const value = hasOptions && selectedOption !== null ? options[selectedOption] : prediction.trim();
      void fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value,
        }),
      }).catch(() => {
        // Non-blocking: prediction recording never interrupts reading
      });
    }
  };

  return (
    <div className="bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[4px_4px_0px_0px_#330C2F]">
      <div className="bg-[#FFADAD] px-4 sm:px-6 py-3 border-b-3 border-brand-dark flex items-center gap-2">
        <Target className="w-4 h-4 text-brand-dark shrink-0" aria-hidden="true" />
        <span className="text-xs font-black uppercase tracking-[0.12em]">
          Mental Prediction Task
        </span>
      </div>
      <div className="p-4 sm:p-6 space-y-5">
        <div className="text-[17px] font-bold text-brand-dark leading-snug">
          {question ? <RichText text={question} /> : <MissingFieldNote field="content" />}
        </div>

        {!isRevealed ? (
          <div className="space-y-4">
            {hasOptions ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3" role="radiogroup" aria-label="Prediction options">
                {options.map((opt, idx) => {
                  const chosen = selectedOption === idx;
                  return (
                    <button
                      key={idx}
                      type="button"
                      role="radio"
                      aria-checked={chosen}
                      onClick={() => setSelectedOption(idx)}
                      className={cn(
                        'p-3.5 text-left rounded-neo-sm font-bold text-sm transition-colors flex items-center gap-2.5',
                        chosen
                          ? 'bg-[#7B287D] text-white'
                          : 'bg-slate-50 text-brand-dark hover:bg-[#F1D6FF]/40 border-l-3 border-brand-dark/20'
                      )}
                    >
                      <span
                        className={cn(
                          'w-6 h-6 rounded-full flex items-center justify-center text-xs font-black shrink-0',
                          chosen
                            ? 'bg-white text-[#7B287D]'
                            : 'bg-white text-brand-dark/70'
                        )}
                      >
                        {chosen ? '✓' : idx + 1}
                      </span>
                      <span className="min-w-0">
                        <RichText text={opt} />
                      </span>
                    </button>
                  );
                })}
              </div>
            ) : (
              <textarea
                value={prediction}
                onChange={(e) => setPrediction(e.target.value)}
                placeholder="Type your prediction here first (at least 3 characters)..."
                aria-label="Your prediction"
                className="w-full p-4 h-24 bg-slate-50 border-2 border-brand-dark/15 rounded-neo-sm font-bold text-sm outline-none focus:border-[#7B287D] focus:bg-white transition-colors"
              />
            )}
            <button
              type="button"
              onClick={handleReveal}
              disabled={!canReveal}
              className="w-full py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-30 disabled:cursor-not-allowed"
            >
              Commit &amp; Reveal Reality
            </button>
          </div>
        ) : (
          <div className="animate-in zoom-in-95 duration-300 space-y-4">
            <div className="p-4 bg-green-50 border-l-3 border-green-600 rounded-neo-sm flex items-start gap-2.5">
              <CheckCircle2 className="w-4 h-4 text-green-700 shrink-0 mt-0.5" aria-hidden="true" />
              <div className="min-w-0">
                <span className="text-xs font-black uppercase text-green-700 tracking-[0.12em] block mb-1">
                  The Reality
                </span>
                <div className="text-base font-bold text-brand-dark">
                  {answer ? <RichText text={answer} /> : <MissingFieldNote field="data.answer" />}
                </div>
              </div>
            </div>
            {explanation && (
              <div className="p-4 bg-slate-50 border-l-3 border-brand-dark/30 rounded-neo-sm">
                <span className="text-xs font-black uppercase text-brand-dark/55 tracking-[0.12em] block mb-1">
                  Expert Reasoning
                </span>
                <div className="text-sm font-medium text-brand-dark/80 leading-relaxed">
                  <RichText text={explanation} />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

const ComparisonBlock = ({ items, headers, title }: BlockProps) => (
  <div className="border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F] overflow-hidden">
    {title && (
      <div className="px-4 py-3 bg-[#F1D6FF] border-b-3 border-brand-dark font-heading font-black text-sm uppercase tracking-wider text-brand-dark">
        <RichText text={title} />
      </div>
    )}
    <div className="overflow-x-auto">
      <table className="w-full min-w-[480px] text-left border-collapse bg-white">
        <thead>
          <tr className="bg-slate-100 border-b-3 border-brand-dark">
            {headers?.map((h, i) => (
              <th
                key={i}
                className={cn(
                  'p-3 sm:p-4 text-xs font-black uppercase tracking-[0.12em] text-brand-dark/75 whitespace-nowrap',
                  i === 0 && 'sticky left-0 z-10 bg-slate-100 border-r-2 border-brand-dark/15'
                )}
              >
                <RichText text={h} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {items?.map((row, i) => (
            <tr
              key={i}
              className="border-b border-brand-dark/10 last:border-0 hover:bg-slate-50/50 transition-colors"
            >
              {row.map((cell, j) => (
                <td
                  key={j}
                  className={cn(
                    'p-3 sm:p-4 text-sm font-medium text-brand-dark/85 align-top',
                    j === 0 &&
                      'sticky left-0 z-10 bg-white border-r-2 border-brand-dark/10 font-bold text-brand-dark'
                  )}
                >
                  {typeof cell === 'string' ? <RichText text={cell} /> : String(cell ?? '')}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  </div>
);

const TextBlock = ({ content }: BlockProps) => {
  if (typeof content === 'string') {
    return (
      <div className="prose-reading font-body">
        <RichText text={content} />
      </div>
    );
  }
  if (Array.isArray(content)) {
    return (
      <div className="prose prose-slate max-w-none prose-reading font-body">
        <PortableText value={content as PortableTextBlock[]} />
      </div>
    );
  }
  return <MissingFieldNote field="content" />;
};

export const BlockRegistry: Record<BlockType, React.FC<BlockProps>> = {
  text: ({ content }) => <TextBlock content={content} />,
  'mental-model': ({ meta, content }) => (
    <MentalModelBlock anchor={meta?.anchor} content={content} />
  ),
  pitfall: ({ meta }) => (
    <PitfallBlock misconception={meta?.misconception} correction={meta?.correction} />
  ),
  analogy: ({ title, content }) => <AnalogyBlock title={title} content={content} />,
  'socratic-prompt': ({ id, content, meta }) => (
    <SocraticBlock id={id} question={asString(content)} hint={meta?.insight} />
  ),
  'worked-example': ({ title, content, question, data, meta }) => (
    <WorkedExampleBlock
      title={title}
      content={content}
      question={question}
      steps={Array.isArray(data) ? (data as WorkedExampleStep[]) : []}
      insight={meta?.insight}
    />
  ),
  visualizer: ({ id, chapterId, data, meta, title }) => {
    const d = asRecord(data);
    return (
      <Visualizer
        name={asString(d.lens)}
        data={d.visualizerData ?? d}
        title={title || meta?.anchor}
        blockId={id}
        chapterId={chapterId}
      />
    );
  },
  story: ({ title, content }) => <StoryBlock title={title} content={content} type="story" />,
  'case-study': ({ title, content }) => (
    <StoryBlock title={title} content={content} type="case-study" />
  ),
  'think-aloud': ({ content }) => <ThinkAloudBlock content={content} />,
  counterexample: ({ meta, title, content }) => (
    <CounterExampleBlock
      misconception={meta?.misconception}
      correction={meta?.correction}
      title={title}
      content={content}
    />
  ),
  'formula-intuition': ({ data, content, meta }) => {
    const d = asRecord(data);
    const symbols = Array.isArray(d.symbols) ? (d.symbols as FormulaSymbol[]) : undefined;
    return (
      <FormulaIntuitionBlock
        formula={asString(d.formula)}
        symbols={symbols}
        explanation={asString(content)}
        intuition={meta?.insight}
      />
    );
  },
  'prediction-prompt': ({ id, chapterId, content, data }) => {
    const d = asRecord(data);
    const options = Array.isArray(d.options)
      ? d.options.filter((x): x is string => typeof x === 'string')
      : undefined;
    return (
      <PredictionBlock
        id={id}
        chapterId={chapterId}
        question={asString(content)}
        answer={asString(d.answer)}
        explanation={asString(d.explanation)}
        options={options}
      />
    );
  },
  comparison: ({ data, title }) => {
    const d = asRecord(data);
    return (
      <ComparisonBlock
        title={title}
        items={Array.isArray(d.items) ? (d.items as unknown[][]) : undefined}
        headers={Array.isArray(d.headers) ? (d.headers as string[]) : undefined}
      />
    );
  },
  comparator: ({ data }) => {
    const d = asRecord(data);
    return <Visualizer name="comparator" data={d.visualizerData ?? d} />;
  },
  pipeline: ({ data, title }) => {
    const d = asRecord(data);
    return <Visualizer name="pipeline" data={d.visualizerData ?? d} title={title} />;
  },
  'concept-map': ({ data, title }) => {
    const d = asRecord(data);
    return (
      <Visualizer
        name={asString(d.lens) || 'pipeline'}
        data={d.visualizerData ?? d}
        title={title || 'Structural Logic: Concept Map'}
      />
    );
  },
  diagram: ({ data, title }) => {
    const d = asRecord(data);
    return (
      <Visualizer
        name={asString(d.lens) || 'graph'}
        data={d.visualizerData ?? d}
        title={title || 'Visual Schematic'}
      />
    );
  },
  simulation: ({ data, title }) => {
    const d = asRecord(data);
    return (
      <Visualizer
        name="simulator"
        data={d.visualizerData ?? d}
        title={title || 'Dynamic Simulation'}
      />
    );
  },
  // Tier 1 blocks (B1-B10)
  callout: ({ data }) => <CalloutBlock data={asRecord(data) as CalloutData} />,
  figure: ({ data }) => <FigureBlock data={asRecord(data) as FigureData} />,
  'go-deeper': ({ title, content, data, chapterId }) => (
    <GoDeeperBlock
      title={title}
      content={asString(content) || undefined}
      data={asRecord(data) as GoDeeperData}
      renderNestedBlock={(nested, idx) => {
        if (!nested || typeof nested !== 'object') return null;
        const nb = nested as BlockProps;
        // Enforce 1-level nesting limit (Rule B3)
        if (nb.type === 'go-deeper') return null;
        return <TeachingBlock key={nb.id || idx} block={nb} chapterId={chapterId} />;
      }}
    />
  ),
  summary: ({ title, data }) => <SummaryBlock title={title} data={asRecord(data) as SummaryData} />,
  'quick-check': ({ id, chapterId, title, data }) => (
    <QuickCheckBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as QuickCheckData}
    />
  ),
  'runnable-code': ({ title, data }) => (
    <RunnableCodeBlock title={title} data={asRecord(data) as RunnableCodeData} />
  ),
  'notebook-code': ({ title, data }) => (
    <NotebookCodeBlock title={title} data={asRecord(data) as NotebookCodeData} />
  ),
  'fill-step': ({ id, chapterId, title, data }) => (
    <FillStepBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as FillStepData}
    />
  ),
  'spot-the-error': ({ id, chapterId, title, data }) => (
    <SpotTheErrorBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as SpotTheErrorData}
    />
  ),
  'flip-cards': ({ id, chapterId, title, data }) => (
    <FlipCardsBlock id={id} chapterId={chapterId} title={title} data={asRecord(data) as FlipCardsData} />
  ),
  'drag-order': ({ id, chapterId, title, data }) => (
    <DragOrderBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as DragOrderData}
    />
  ),
  // Tier 2 blocks (B11-B13)
  matching: ({ id, chapterId, title, data }) => (
    <MatchingBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as MatchingData}
    />
  ),
  'code-trace': ({ id, chapterId, title, data }) => (
    <CodeTraceBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as CodeTraceData}
    />
  ),
  'explain-back': ({ id, chapterId, title, data }) => (
    <ExplainBackBlock
      id={id}
      chapterId={chapterId}
      title={title}
      data={asRecord(data) as ExplainBackData}
    />
  ),
};

export default function TeachingBlock({
  block,
  chapterId,
}: {
  block: BlockProps;
  chapterId?: string;
}) {
  const Component = BlockRegistry[block.type as BlockType];
  if (!Component) {
    if (!IS_DEV) return null;
    return (
      <div
        role="alert"
        className="bg-red-50 border-3 border-red-600 p-4 rounded-neo flex items-center gap-3 text-red-900 my-4"
      >
        <AlertTriangle className="w-5 h-5 text-red-600 shrink-0" aria-hidden="true" />
        <p className="text-xs font-black">
          Unknown block type <code className="font-code bg-red-100 px-1.5 py-0.5 rounded">{block.type || 'unknown'}</code>
        </p>
      </div>
    );
  }
  return (
    <div id={block.id || undefined} className={getBlockWidthClass(block)}>
      <Component {...block} chapterId={chapterId ?? block.chapterId} />
    </div>
  );
}
