'use client';

import React, { useState, useMemo } from 'react';
import { Boxes, ArrowRight, CheckCircle2, XCircle, Loader2, RotateCcw, Lock } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  computeTensorBoxMetrics,
  computeTensorElements,
  formatTensorShape,
} from '@/lib/deep-learning';

export interface TensorStep {
  label: string;
  shape: number[];
}

export interface TensorShapeQuizItem {
  atStep: number;
  answer?: number[]; // stripped on client by toPublicChapter()
}

export interface TensorShapeData {
  steps?: TensorStep[];
  quiz?: TensorShapeQuizItem[];
  instructions?: string;
}

const DEFAULT_STEPS: TensorStep[] = [
  { label: 'Input batch', shape: [32, 3, 28, 28] },
  { label: 'Conv 3→16, k=3, p=1', shape: [32, 16, 28, 28] },
  { label: 'MaxPool 2', shape: [32, 16, 14, 14] },
  { label: 'Flatten', shape: [32, 3136] },
];

export default function TensorShapeVisualizer({
  data,
  title,
  className,
  blockId,
  chapterId,
}: {
  data?: TensorShapeData;
  title?: string;
  className?: string;
  blockId?: string;
  chapterId?: string;
}) {
  const steps = data?.steps && data.steps.length > 0 ? data.steps : DEFAULT_STEPS;
  const quizSteps = useMemo(
    () => new Set((data?.quiz ?? []).map((q) => q.atStep)),
    [data]
  );

  const [inputs, setInputs] = useState<Record<number, string>>({});
  const [revealedShapes, setRevealedShapes] = useState<Record<number, number[]>>({});
  const [feedback, setFeedback] = useState<
    Record<number, { correct: boolean; message: string }>
  >({});
  const [checkingStep, setCheckingStep] = useState<number | null>(null);

  const checkQuizStep = async (atStep: number) => {
    const raw = (inputs[atStep] ?? '').trim();
    if (!raw) return;

    // If wired inside a chapter with blockId, grade strictly on the server (Rule 0.4)
    if (chapterId && blockId) {
      setCheckingStep(atStep);
      try {
        const res = await fetch('/api/check-answer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            chapterId,
            kind: 'block',
            questionId: blockId,
            value: { atStep, shape: raw },
          }),
        });
        const payload = await res.json().catch(() => ({}));
        const ok = Boolean(payload.correct);
        if (Array.isArray(payload.reveal)) {
          setRevealedShapes((prev) => ({
            ...prev,
            [atStep]: payload.reveal.map((n: unknown) => Number(n)),
          }));
        }
        setFeedback((prev) => ({
          ...prev,
          [atStep]: {
            correct: ok,
            message: ok
              ? 'Exact shape!'
              : Array.isArray(payload.reveal)
                ? `Revealed shape: (${payload.reveal.join(', ')})`
                : 'Not quite — check the layer dimensions and try again.',
          },
        }));
      } catch {
        setFeedback((prev) => ({
          ...prev,
          [atStep]: { correct: false, message: 'Network error while checking shape.' },
        }));
      } finally {
        setCheckingStep(null);
      }
      return;
    }

    // Fallback for standalone gallery preview without chapterId
    const expected = steps[atStep]?.shape ?? [];
    const parsed = raw
      .replace(/[\[\]()]/g, '')
      .split(/[,\s×x]+/)
      .filter(Boolean)
      .map(Number);
    const ok =
      parsed.length === expected.length &&
      parsed.every((n, i) => Number.isFinite(n) && n === expected[i]);
    if (ok) {
      setRevealedShapes((prev) => ({ ...prev, [atStep]: expected }));
    }
    setFeedback((prev) => ({
      ...prev,
      [atStep]: {
        correct: ok,
        message: ok ? 'Exact shape!' : 'Not quite — try comma-separated dimensions (e.g. 32, 16, 14, 14).',
      },
    }));
  };

  const reset = () => {
    setInputs({});
    setRevealedShapes({});
    setFeedback({});
  };

  return (
    <div
      className={cn(
        'bg-white border-3 border-brand-dark rounded-neo shadow-[6px_6px_0px_0px_#330C2F] overflow-hidden',
        className
      )}
    >
      {/* Header */}
      <div className="px-5 py-3.5 bg-[#F1D6FF] border-b-3 border-brand-dark flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Boxes className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Tensor Shape Pipeline'}
          </span>
        </div>
        {quizSteps.size > 0 && (
          <button
            type="button"
            onClick={reset}
            aria-label="Reset tensor shape quiz"
            className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100"
          >
            <RotateCcw className="w-3.5 h-3.5 text-brand-dark" />
          </button>
        )}
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      {/* Pipeline Steps */}
      <div className="p-5 overflow-x-auto">
        <div className="flex flex-wrap lg:flex-nowrap items-center justify-center gap-4">
          {steps.map((step, idx) => {
            const isQuizStep = quizSteps.has(idx);
            const isSolvedOrRevealed = Boolean(revealedShapes[idx]);
            const isHidden = isQuizStep && !isSolvedOrRevealed;
            const displayShape = isSolvedOrRevealed ? revealedShapes[idx] : step.shape;
            const box = computeTensorBoxMetrics(displayShape);
            const totalEls = computeTensorElements(displayShape);
            const fb = feedback[idx];

            return (
              <React.Fragment key={idx}>
                {idx > 0 && (
                  <ArrowRight className="w-5 h-5 text-brand-dark/50 shrink-0 hidden sm:block" />
                )}

                <div className="flex flex-col items-center gap-2.5 p-3.5 bg-slate-50 border-2 border-brand-dark rounded-neo min-w-[165px] max-w-[220px]">
                  <div className="text-[11px] font-black text-center text-brand-dark leading-tight">
                    <RichText text={step.label} />
                  </div>

                  {isHidden ? (
                    <div className="w-full space-y-2 py-2">
                      <div className="flex flex-col items-center justify-center h-20 border-2 border-dashed border-[#7B287D] rounded-neo bg-[#F1D6FF]/35 text-[#7B287D] gap-1">
                        <Lock className="w-4 h-4" />
                        <span className="text-[10px] font-black uppercase">Predict Shape</span>
                      </div>

                      <input
                        type="text"
                        value={inputs[idx] ?? ''}
                        onChange={(e) =>
                          setInputs((prev) => ({ ...prev, [idx]: e.target.value }))
                        }
                        placeholder="e.g. 32, 16, 14, 14"
                        aria-label={`Predict tensor shape for ${step.label}`}
                        className="w-full px-2.5 py-1.5 text-xs font-mono font-bold border-2 border-brand-dark rounded bg-white text-center"
                      />

                      <button
                        type="button"
                        onClick={() => checkQuizStep(idx)}
                        disabled={checkingStep === idx || !(inputs[idx] ?? '').trim()}
                        className="w-full py-1.5 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo text-[10px] font-black uppercase flex items-center justify-center gap-1 disabled:opacity-40"
                      >
                        {checkingStep === idx && <Loader2 className="w-3 h-3 animate-spin" />}
                        Check Shape
                      </button>

                      {fb && (
                        <div
                          className={cn(
                            'text-[10px] font-bold flex items-center gap-1 justify-center',
                            fb.correct ? 'text-emerald-700' : 'text-rose-700'
                          )}
                        >
                          {fb.correct ? (
                            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 shrink-0" />
                          )}
                          <span>{fb.message}</span>
                        </div>
                      )}
                    </div>
                  ) : (
                    <>
                      {/* Scaled 3D stacked tensor visual */}
                      <div className="h-[116px] flex items-center justify-center">
                        <div
                          className="relative"
                          style={{
                            width: `${box.widthPx + (box.depthLayers - 1) * 5}px`,
                            height: `${box.heightPx + (box.depthLayers - 1) * 5}px`,
                          }}
                        >
                          {Array.from({ length: box.depthLayers }).map((_, layer) => {
                            const offset = (box.depthLayers - 1 - layer) * 5;
                            const isFront = layer === box.depthLayers - 1;
                            return (
                              <div
                                key={layer}
                                style={{
                                  width: `${box.widthPx}px`,
                                  height: `${box.heightPx}px`,
                                  left: `${offset}px`,
                                  top: `${offset}px`,
                                }}
                                className={cn(
                                  'absolute rounded border-2 border-brand-dark flex items-center justify-center',
                                  isFront
                                    ? isSolvedOrRevealed
                                      ? 'bg-emerald-200'
                                      : 'bg-[#A7C7E7]'
                                    : 'bg-[#F1D6FF]'
                                )}
                              >
                                {isFront && (
                                  <span className="text-[9px] font-black font-mono text-brand-dark px-1 text-center leading-tight">
                                    {displayShape.join('×')}
                                  </span>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      <div className="text-center space-y-0.5">
                        <div className="px-2 py-0.5 bg-white border-2 border-brand-dark rounded font-mono text-xs font-black text-[#7B287D]">
                          {formatTensorShape(displayShape)}
                        </div>
                        <div className="text-[10px] font-mono text-slate-500">
                          {box.rankLabel} · {totalEls.toLocaleString()} els
                        </div>
                        {fb && (
                          <div className="text-[10px] font-bold text-emerald-700 flex items-center justify-center gap-1 pt-0.5">
                            <CheckCircle2 className="w-3 h-3" /> {fb.message}
                          </div>
                        )}
                      </div>
                    </>
                  )}
                </div>
              </React.Fragment>
            );
          })}
        </div>
      </div>
    </div>
  );
}
