'use client';

import React, { useState, useMemo } from 'react';
import { SlidersHorizontal, RotateCcw } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  computeConfusionMetrics,
  computeROCCurve,
  generateBinaryScores,
} from '@/lib/classical-ml';
import { buildHistogram } from '@/lib/probability-lab';

export interface ThresholdSliderData {
  scores?:
    | { positive: number[]; negative: number[] }
    | { generate: { nPos: number; nNeg: number; separation: number; seed?: number } };
  threshold?: number;
  show?: Array<'histogram' | 'confusion' | 'metrics' | 'roc'>;
  instructions?: string;
}

const DEFAULT_SCORES = {
  positive: [0.9, 0.8, 0.75, 0.4],
  negative: [0.6, 0.3, 0.2, 0.1, 0.05],
};

export default function ThresholdSliderVisualizer({
  data,
  title,
  className,
}: {
  data?: ThresholdSliderData;
  title?: string;
  className?: string;
}) {
  const initThreshold = Math.max(0, Math.min(1, data?.threshold ?? 0.5));
  const [threshold, setThreshold] = useState(initThreshold);

  const showSet = new Set(
    data?.show && data.show.length > 0
      ? data.show
      : (['histogram', 'confusion', 'metrics', 'roc'] as const)
  );

  const { positive, negative } = useMemo(() => {
    const raw = data?.scores;
    if (!raw) return DEFAULT_SCORES;
    if ('generate' in raw && raw.generate) {
      return generateBinaryScores({
        nPos: raw.generate.nPos,
        nNeg: raw.generate.nNeg,
        separation: raw.generate.separation,
        seed: raw.generate.seed ?? 3,
      });
    }
    if ('positive' in raw && 'negative' in raw) {
      return { positive: raw.positive, negative: raw.negative };
    }
    return DEFAULT_SCORES;
  }, [data]);

  const metrics = useMemo(
    () => computeConfusionMetrics(positive, negative, threshold),
    [positive, negative, threshold]
  );

  const roc = useMemo(() => computeROCCurve(positive, negative), [positive, negative]);

  const histPos = useMemo(() => buildHistogram(positive, 0, 1, false, 20), [positive]);
  const histNeg = useMemo(() => buildHistogram(negative, 0, 1, false, 20), [negative]);

  // Histogram SVG
  const hW = 400;
  const hH = 185;
  const hPadL = 32;
  const hPadR = 14;
  const hPadT = 18;
  const hPadB = 28;
  const hInnerW = hW - hPadL - hPadR;
  const hInnerH = hH - hPadT - hPadB;
  const maxDens = Math.max(
    0.5,
    ...histPos.map((b) => b.density),
    ...histNeg.map((b) => b.density)
  );
  const hToX = (s: number) => hPadL + Math.max(0, Math.min(1, s)) * hInnerW;
  const hToY = (d: number) => hPadT + hInnerH - (d / (maxDens * 1.15)) * hInnerH;

  // ROC SVG
  const rSize = 230;
  const rPad = 32;
  const rInner = rSize - rPad * 2;
  const rToX = (fpr: number) => rPad + fpr * rInner;
  const rToY = (tpr: number) => rPad + rInner - tpr * rInner;

  const rocPath = roc.points
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${rToX(pt.fpr).toFixed(1)},${rToY(pt.tpr).toFixed(1)}`)
    .join(' ');
  const rocArea = `${rocPath} L ${rToX(1).toFixed(1)},${rToY(0).toFixed(1)} L ${rToX(0).toFixed(1)},${rToY(0).toFixed(1)} Z`;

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
          <SlidersHorizontal className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Classification Threshold & ROC Explorer'}
          </span>
        </div>
        <button
          type="button"
          onClick={() => setThreshold(initThreshold)}
          aria-label="Reset threshold"
          className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100"
        >
          <RotateCcw className="w-3.5 h-3.5 text-brand-dark" />
        </button>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      {/* Threshold Slider Bar */}
      <div className="px-5 py-3.5 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center gap-4">
        <span className="text-xs font-black uppercase tracking-wider text-brand-dark">
          Decision Threshold τ
        </span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={threshold}
          onChange={(e) => setThreshold(parseFloat(e.target.value))}
          aria-label="Classification threshold"
          className="flex-1 min-w-[160px] accent-[#7B287D]"
        />
        <span className="px-3 py-1 bg-[#7B287D] text-white font-mono font-black text-sm rounded-neo border-2 border-brand-dark">
          τ = {threshold.toFixed(2)}
        </span>
      </div>

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left column: Histogram + Confusion Matrix */}
        <div className="lg:col-span-7 space-y-4">
          {showSet.has('histogram') && (
            <div>
              <div className="flex items-center justify-between text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1">
                <span>Score Distribution (Negative vs Positive)</span>
                <span className="font-mono">
                  Pos={positive.length} · Neg={negative.length}
                </span>
              </div>
              <svg
                viewBox={`0 0 ${hW} ${hH}`}
                className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
                role="img"
                aria-label="Score histogram with threshold line"
              >
                <line x1={hPadL} y1={hPadT + hInnerH} x2={hW - hPadR} y2={hPadT + hInnerH} stroke="#330C2F" strokeWidth={1.5} />

                {/* Negative bars */}
                {histNeg.map((b, i) => {
                  const x0 = hToX(b.x0);
                  const x1 = hToX(b.x1);
                  const y = hToY(b.density);
                  return (
                    <rect
                      key={`neg-${i}`}
                      x={x0}
                      y={y}
                      width={Math.max(1, x1 - x0 - 1)}
                      height={Math.max(0, hPadT + hInnerH - y)}
                      fill="#F59E0B"
                      fillOpacity={0.5}
                      stroke="#B45309"
                      strokeWidth={0.7}
                    />
                  );
                })}

                {/* Positive bars */}
                {histPos.map((b, i) => {
                  const x0 = hToX(b.x0);
                  const x1 = hToX(b.x1);
                  const y = hToY(b.density);
                  return (
                    <rect
                      key={`pos-${i}`}
                      x={x0}
                      y={y}
                      width={Math.max(1, x1 - x0 - 1)}
                      height={Math.max(0, hPadT + hInnerH - y)}
                      fill="#7B287D"
                      fillOpacity={0.55}
                      stroke="#330C2F"
                      strokeWidth={0.7}
                    />
                  );
                })}

                {/* Threshold line */}
                <line
                  x1={hToX(threshold)}
                  y1={hPadT - 4}
                  x2={hToX(threshold)}
                  y2={hPadT + hInnerH}
                  stroke="#330C2F"
                  strokeWidth={3}
                />
                <text
                  x={Math.min(hW - 44, Math.max(hPadL + 4, hToX(threshold) + 4))}
                  y={hPadT + 8}
                  className="fill-brand-dark text-[9px] font-black font-mono"
                >
                  τ={threshold.toFixed(2)}
                </text>

                {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                  <text key={t} x={hToX(t)} y={hH - 8} textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">
                    {t.toFixed(2)}
                  </text>
                ))}
              </svg>
            </div>
          )}

          {/* Confusion Matrix */}
          {showSet.has('confusion') && (
            <div>
              <div className="text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1.5">
                Confusion Matrix
              </div>
              <div className="grid grid-cols-2 gap-2.5 text-center">
                <div className="p-3 rounded-neo border-2 border-brand-dark bg-emerald-100/80">
                  <div className="text-[10px] font-black uppercase text-emerald-900">
                    True Positive (TP)
                  </div>
                  <div className="text-2xl font-heading font-black text-emerald-950">{metrics.tp}</div>
                  <div className="text-[10px] text-emerald-800">Actual + · Pred +</div>
                </div>
                <div className="p-3 rounded-neo border-2 border-brand-dark bg-amber-100/80">
                  <div className="text-[10px] font-black uppercase text-amber-900">
                    False Positive (FP)
                  </div>
                  <div className="text-2xl font-heading font-black text-amber-950">{metrics.fp}</div>
                  <div className="text-[10px] text-amber-800">Actual − · Pred +</div>
                </div>
                <div className="p-3 rounded-neo border-2 border-brand-dark bg-rose-100/80">
                  <div className="text-[10px] font-black uppercase text-rose-900">
                    False Negative (FN)
                  </div>
                  <div className="text-2xl font-heading font-black text-rose-950">{metrics.fn}</div>
                  <div className="text-[10px] text-rose-800">Actual + · Pred −</div>
                </div>
                <div className="p-3 rounded-neo border-2 border-brand-dark bg-slate-100">
                  <div className="text-[10px] font-black uppercase text-slate-700">
                    True Negative (TN)
                  </div>
                  <div className="text-2xl font-heading font-black text-brand-dark">{metrics.tn}</div>
                  <div className="text-[10px] text-slate-600">Actual − · Pred −</div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right column: Metrics + ROC Curve */}
        <div className="lg:col-span-5 space-y-4">
          {showSet.has('metrics') && (
            <div className="grid grid-cols-2 gap-2">
              <div className="p-2.5 bg-[#F1D6FF]/50 border-2 border-brand-dark rounded-neo">
                <div className="text-[10px] font-black uppercase text-[#7B287D]">Precision</div>
                <div className="font-mono font-black text-lg text-brand-dark">
                  {(metrics.precision * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-2.5 bg-[#A7C7E7]/45 border-2 border-brand-dark rounded-neo">
                <div className="text-[10px] font-black uppercase text-sky-900">Recall (TPR)</div>
                <div className="font-mono font-black text-lg text-brand-dark">
                  {(metrics.recall * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-2.5 bg-white border-2 border-brand-dark rounded-neo">
                <div className="text-[10px] font-black uppercase text-slate-600">F1 Score</div>
                <div className="font-mono font-black text-lg text-[#7B287D]">
                  {metrics.f1.toFixed(3)}
                </div>
              </div>
              <div className="p-2.5 bg-white border-2 border-brand-dark rounded-neo">
                <div className="text-[10px] font-black uppercase text-slate-600">Accuracy</div>
                <div className="font-mono font-black text-lg text-brand-dark">
                  {(metrics.accuracy * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          )}

          {showSet.has('roc') && (
            <div>
              <div className="flex items-center justify-between text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1">
                <span>ROC Curve</span>
                <span className="px-2 py-0.5 bg-[#7B287D] text-white rounded font-mono">
                  AUC = {roc.auc.toFixed(3)}
                </span>
              </div>
              <svg
                viewBox={`0 0 ${rSize} ${rSize}`}
                className="w-full max-w-[260px] mx-auto h-auto bg-white border-2 border-brand-dark rounded-neo"
                role="img"
                aria-label={`ROC curve with AUC ${roc.auc.toFixed(3)}`}
              >
                <rect x={rPad} y={rPad} width={rInner} height={rInner} fill="#FAFAFC" stroke="#330C2F" strokeWidth={1.5} />
                {/* Random classifier diagonal */}
                <line x1={rToX(0)} y1={rToY(0)} x2={rToX(1)} y2={rToY(1)} stroke="#94A3B8" strokeWidth={1.5} strokeDasharray="4 4" />
                {/* AUC fill */}
                <path d={rocArea} fill="#7B287D" fillOpacity={0.14} />
                {/* ROC curve */}
                <path d={rocPath} fill="none" stroke="#7B287D" strokeWidth={2.5} />
                {/* Current threshold operating point */}
                <circle
                  cx={rToX(metrics.fpr)}
                  cy={rToY(metrics.tpr)}
                  r={6}
                  fill="#F59E0B"
                  stroke="#330C2F"
                  strokeWidth={2}
                />
                <text x={rSize / 2} y={rSize - 8} textAnchor="middle" className="fill-slate-600 text-[9px] font-bold">
                  FPR ({metrics.fpr.toFixed(2)})
                </text>
                <text
                  x={12}
                  y={rSize / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 12 ${rSize / 2})`}
                  className="fill-slate-600 text-[9px] font-bold"
                >
                  TPR ({metrics.tpr.toFixed(2)})
                </text>
              </svg>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
