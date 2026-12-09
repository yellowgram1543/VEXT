'use client';

import React, { useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  RotateCcw,
  Terminal,
  CheckCircle2,
  XCircle,
  Loader2,
  Eye,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface TraceStep {
  line: number; // 1-based line number
  vars: Record<string, unknown>;
  note?: string;
}

export interface TracePredict {
  atStep: number;
  variable: string;
}

export interface CodeTraceData {
  code?: string;
  trace?: TraceStep[];
  predict?: TracePredict[];
}

interface PredictState {
  input: string;
  solved: boolean;
  revealed: boolean;
  wrongTries: number;
  checking: boolean;
  revealValue?: unknown;
}

function formatVarVal(v: unknown): string {
  if (typeof v === 'string') return v;
  return JSON.stringify(v);
}

export default function CodeTraceBlock({
  id,
  chapterId,
  title,
  data,
}: {
  id?: string;
  chapterId?: string;
  title?: string;
  data?: CodeTraceData;
}) {
  const codeLines = (data?.code || '').replace(/\r\n?/g, '\n').split('\n');
  const trace = Array.isArray(data?.trace) ? data.trace : [];
  const predictList = Array.isArray(data?.predict) ? data.predict : [];

  const [stepIdx, setStepIdx] = useState(0);
  const [predictions, setPredictions] = useState<Record<number, PredictState>>({});

  if (trace.length === 0) {
    return process.env.NODE_ENV !== 'production' ? (
      <div className="my-4 font-code text-xs text-slate-400">missing: data.trace</div>
    ) : null;
  }

  const current = trace[stepIdx];
  const prev = stepIdx > 0 ? trace[stepIdx - 1] : null;
  const activePredict = predictList.find((p) => p.atStep === stepIdx);
  const predState = predictions[stepIdx] ?? {
    input: '',
    solved: false,
    revealed: false,
    wrongTries: 0,
    checking: false,
  };
  const needsPredict = Boolean(activePredict && !predState.solved && !predState.revealed);

  const updatePred = (patch: Partial<PredictState>) => {
    setPredictions((old) => ({
      ...old,
      [stepIdx]: { ...predState, ...patch },
    }));
  };

  const handleCheckPredict = async () => {
    if (!activePredict || !chapterId || !id || !predState.input.trim()) return;
    updatePred({ checking: true });
    try {
      const res = await fetch('/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId,
          kind: 'block',
          questionId: id,
          value: {
            atStep: stepIdx,
            variable: activePredict.variable,
            answer: predState.input.trim(),
          },
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as {
        correct?: boolean;
        reveal?: unknown;
      };
      if (payload.correct) {
        updatePred({ checking: false, solved: true, revealValue: payload.reveal });
      } else {
        updatePred({
          checking: false,
          wrongTries: predState.wrongTries + 1,
          revealValue: payload.reveal,
        });
      }
    } catch {
      updatePred({ checking: false });
    }
  };

  const varEntries = Object.entries(current.vars || {});

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#330C2F] text-white px-5 py-3 border-b-3 border-brand-dark flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-[#F1D6FF] shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest">
            <RichText text={title || 'Code Trace'} />
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[10px] font-black uppercase tracking-widest text-white/70">
            Step {stepIdx + 1} / {trace.length}
          </span>
          <button
            type="button"
            onClick={() => {
              setStepIdx(0);
              setPredictions({});
            }}
            aria-label="Reset trace"
            className="p-1.5 bg-white/10 hover:bg-white/20 rounded text-white"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 border-b-3 border-brand-dark">
        {/* Highlighted code pane */}
        <div className="lg:col-span-3 bg-[#1e1e2f] p-4 overflow-x-auto font-code text-xs sm:text-sm">
          {codeLines.map((line, i) => {
            const lineNum = i + 1;
            const isCurrent = current.line === lineNum;
            return (
              <div
                key={lineNum}
                className={cn(
                  'flex items-center gap-3 px-2 py-0.5 rounded',
                  isCurrent ? 'bg-[#7B287D]/70 text-white font-bold' : 'text-slate-300'
                )}
              >
                <span className="w-5 text-right text-white/35 select-none shrink-0">
                  {lineNum}
                </span>
                <span className="whitespace-pre">{line || ' '}</span>
              </div>
            );
          })}
        </div>

        {/* Variable table */}
        <div className="lg:col-span-2 bg-slate-50 p-4 border-t-3 lg:border-t-0 lg:border-l-3 border-brand-dark flex flex-col gap-3">
          <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/55">
            Variables (line {current.line})
          </span>
          <table className="w-full text-left border-collapse font-code text-xs bg-white border-2 border-brand-dark rounded-neo-sm overflow-hidden">
            <thead>
              <tr className="bg-slate-100 border-b-2 border-brand-dark">
                <th className="px-3 py-1.5 font-black uppercase text-[10px]">Name</th>
                <th className="px-3 py-1.5 font-black uppercase text-[10px]">Value</th>
              </tr>
            </thead>
            <tbody>
              {varEntries.map(([name, val]) => {
                const isHiddenPredict = needsPredict && activePredict?.variable === name;
                const changed =
                  prev === null ||
                  !(name in (prev.vars || {})) ||
                  formatVarVal(prev.vars?.[name]) !== formatVarVal(val);
                return (
                  <tr
                    key={name}
                    className={cn(
                      'border-b border-brand-dark/10 last:border-0',
                      changed && !isHiddenPredict && 'bg-[#F1D6FF]/45 font-black'
                    )}
                  >
                    <td className="px-3 py-1.5 text-[#7B287D] font-bold">{name}</td>
                    <td className="px-3 py-1.5 text-brand-dark">
                      {isHiddenPredict ? '?' : formatVarVal(val)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          {current.note && !needsPredict && (
            <div className="p-3 bg-[#E0FAFF] border-2 border-[#A7C7E7] rounded-neo-sm text-xs font-bold text-[#0077B6]">
              <RichText text={current.note} />
            </div>
          )}

          {activePredict && (
            <div className="p-3 bg-[#F1D6FF]/35 border-2 border-[#7B287D] rounded-neo-sm space-y-2.5">
              <p className="text-[11px] font-black text-brand-dark">
                Predict <code className="font-code bg-white px-1 rounded">{activePredict.variable}</code> at step {stepIdx + 1}:
              </p>
              {needsPredict ? (
                <>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={predState.input}
                      onChange={(e) => updatePred({ input: e.target.value })}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') void handleCheckPredict();
                      }}
                      placeholder="Value..."
                      aria-label={`Predict ${activePredict.variable}`}
                      className="flex-1 px-2.5 py-1.5 bg-white border-2 border-brand-dark rounded text-xs font-code font-bold"
                    />
                    <button
                      type="button"
                      disabled={predState.checking || !predState.input.trim() || !chapterId || !id}
                      onClick={() => void handleCheckPredict()}
                      className="px-3 py-1.5 bg-[#7B287D] text-white border-2 border-brand-dark rounded text-[10px] font-black uppercase tracking-widest disabled:opacity-35 flex items-center gap-1"
                    >
                      {predState.checking && <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />}
                      Check
                    </button>
                  </div>
                  {predState.wrongTries > 0 && (
                    <div className="flex items-center justify-between text-[11px] font-bold text-red-700">
                      <span className="flex items-center gap-1">
                        <XCircle className="w-3.5 h-3.5" aria-hidden="true" /> Try again
                      </span>
                      {predState.wrongTries >= 2 && (
                        <button
                          type="button"
                          onClick={() => updatePred({ revealed: true })}
                          className="inline-flex items-center gap-1 text-[#7B287D] underline font-black uppercase text-[10px]"
                        >
                          <Eye className="w-3 h-3" aria-hidden="true" /> Reveal
                        </button>
                      )}
                    </div>
                  )}
                </>
              ) : (
                <p className="text-xs font-black text-green-800 flex items-center gap-1.5">
                  <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
                  {predState.solved ? '✓ Correct!' : 'Revealed'} ({activePredict.variable} ={' '}
                  {formatVarVal(current.vars?.[activePredict.variable])})
                </p>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Stepper bar */}
      <div className="px-5 py-3 bg-white flex items-center justify-between gap-3">
        <button
          type="button"
          disabled={stepIdx === 0}
          onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
          className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1 disabled:opacity-30 shadow-[3px_3px_0px_0px_#330C2F]"
        >
          <ChevronLeft className="w-4 h-4" aria-hidden="true" /> Back
        </button>

        <button
          type="button"
          disabled={stepIdx >= trace.length - 1 || needsPredict}
          onClick={() => setStepIdx((i) => Math.min(trace.length - 1, i + 1))}
          className="px-4 py-2 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1 disabled:opacity-30 shadow-[3px_3px_0px_0px_#330C2F]"
        >
          Next <ChevronRight className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
