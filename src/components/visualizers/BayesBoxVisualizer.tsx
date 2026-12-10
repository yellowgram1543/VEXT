'use client';

import React, { useState, useMemo } from 'react';
import { RotateCcw, Sparkles, Scale } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { computeBayesBox } from '@/lib/probability-lab';

export interface BayesBoxData {
  hypothesis?: string;
  evidence?: string;
  prior?: number;
  likelihood?: number;
  falsePositive?: number;
  editable?: boolean;
  population?: number;
  instructions?: string;
}

function fmtCount(v: number): string {
  if (v >= 100) return Math.round(v).toLocaleString();
  if (v >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

export default function BayesBoxVisualizer({
  data,
  title,
  className,
}: {
  data?: BayesBoxData;
  title?: string;
  className?: string;
}) {
  const initPrior = data?.prior ?? 0.01;
  const initLikelihood = data?.likelihood ?? 0.95;
  const initFalsePos = data?.falsePositive ?? 0.05;
  const hypothesis = data?.hypothesis || 'Hypothesis H';
  const evidence = data?.evidence || 'Evidence E';
  const editable = data?.editable !== false;
  const population = Math.max(1, Math.round(data?.population ?? 1000));

  const [prior, setPrior] = useState(initPrior);
  const [likelihood, setLikelihood] = useState(initLikelihood);
  const [falsePositive, setFalsePositive] = useState(initFalsePos);
  const [boostRarePrior, setBoostRarePrior] = useState(initPrior < 0.08);

  const stats = useMemo(
    () =>
      computeBayesBox({
        prior,
        likelihood,
        falsePositive,
        population,
      }),
    [prior, likelihood, falsePositive, population]
  );

  // Visual column split inside the 320x320 unit square
  const sqSize = 300;
  const padLeft = 44;
  const padTop = 36;
  const padRight = 24;
  const padBottom = 42;
  const svgW = padLeft + sqSize + padRight;
  const svgH = padTop + sqSize + padBottom;

  // When prior is tiny (e.g. 0.01), true scale leaves a 3px sliver.
  // Optional "Magnify rare prior" clamps visual width to >=18% while showing a clear badge.
  const visualPrior = boostRarePrior
    ? Math.max(0.18, Math.min(0.82, prior))
    : Math.max(0.015, Math.min(0.985, prior));

  const colLeftW = visualPrior * sqSize;
  const colRightW = sqSize - colLeftW;

  const tpH = Math.max(0, Math.min(1, likelihood)) * sqSize;
  const fnH = sqSize - tpH;
  const fpH = Math.max(0, Math.min(1, falsePositive)) * sqSize;
  const tnH = sqSize - fpH;

  const reset = () => {
    setPrior(initPrior);
    setLikelihood(initLikelihood);
    setFalsePositive(initFalsePos);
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
          <Scale className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Bayes Unit Square'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setBoostRarePrior((v) => !v)}
            className={cn(
              'px-2.5 py-1 text-[10px] font-black uppercase tracking-wider border-2 border-brand-dark rounded-neo transition-colors',
              boostRarePrior ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark hover:bg-slate-50'
            )}
            aria-pressed={boostRarePrior}
          >
            {boostRarePrior ? 'Readable width' : 'True scale'}
          </button>
          {editable && (
            <button
              type="button"
              onClick={reset}
              aria-label="Reset Bayes probabilities"
              className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5 text-brand-dark" />
            </button>
          )}
        </div>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Unit Square SVG */}
        <div className="lg:col-span-7 flex flex-col items-center">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full max-w-[390px] h-auto select-none"
            role="img"
            aria-label={`Bayes unit square for ${hypothesis} given ${evidence}`}
          >
            {/* Top column labels */}
            <text
              x={padLeft + colLeftW / 2}
              y={16}
              textAnchor="middle"
              className="fill-[#7B287D] text-[10px] font-black"
            >
              H ({fmtPct(prior)})
            </text>
            <text
              x={padLeft + colLeftW + colRightW / 2}
              y={16}
              textAnchor="middle"
              className="fill-slate-600 text-[10px] font-black"
            >
              ¬H ({fmtPct(1 - prior)})
            </text>

            {/* Left column: H (Prior) */}
            {/* True Positive: H and E */}
            <rect
              x={padLeft}
              y={padTop}
              width={colLeftW}
              height={tpH}
              fill="#7B287D"
              fillOpacity={0.85}
              stroke="#330C2F"
              strokeWidth={2}
            />
            {colLeftW >= 46 && tpH >= 28 && (
              <g>
                <text
                  x={padLeft + colLeftW / 2}
                  y={padTop + tpH / 2 - 4}
                  textAnchor="middle"
                  className="fill-white text-[10px] font-black"
                >
                  H ∩ E
                </text>
                <text
                  x={padLeft + colLeftW / 2}
                  y={padTop + tpH / 2 + 10}
                  textAnchor="middle"
                  className="fill-white/95 text-[10px] font-bold"
                >
                  {fmtCount(stats.tpCount)}
                </text>
              </g>
            )}

            {/* False Negative: H and not E */}
            <rect
              x={padLeft}
              y={padTop + tpH}
              width={colLeftW}
              height={fnH}
              fill="#F1D6FF"
              fillOpacity={0.55}
              stroke="#330C2F"
              strokeWidth={2}
            />
            {colLeftW >= 46 && fnH >= 26 && (
              <text
                x={padLeft + colLeftW / 2}
                y={padTop + tpH + fnH / 2 + 4}
                textAnchor="middle"
                className="fill-brand-dark text-[9px] font-bold"
              >
                {fmtCount(stats.fnCount)}
              </text>
            )}

            {/* Right column: not H (1 - Prior) */}
            {/* False Positive: not H and E */}
            <rect
              x={padLeft + colLeftW}
              y={padTop}
              width={colRightW}
              height={fpH}
              fill="#F59E0B"
              fillOpacity={0.78}
              stroke="#330C2F"
              strokeWidth={2}
            />
            {colRightW >= 60 && fpH >= 22 && (
              <text
                x={padLeft + colLeftW + colRightW / 2}
                y={padTop + fpH / 2 + 4}
                textAnchor="middle"
                className="fill-brand-dark text-[10px] font-black"
              >
                ¬H ∩ E ({fmtCount(stats.fpCount)})
              </text>
            )}

            {/* True Negative: not H and not E */}
            <rect
              x={padLeft + colLeftW}
              y={padTop + fpH}
              width={colRightW}
              height={tnH}
              fill="#E2E8F0"
              fillOpacity={0.65}
              stroke="#330C2F"
              strokeWidth={2}
            />
            {colRightW >= 60 && tnH >= 28 && (
              <g>
                <text
                  x={padLeft + colLeftW + colRightW / 2}
                  y={padTop + fpH + tnH / 2 - 3}
                  textAnchor="middle"
                  className="fill-slate-600 text-[10px] font-bold"
                >
                  ¬H ∩ ¬E
                </text>
                <text
                  x={padLeft + colLeftW + colRightW / 2}
                  y={padTop + fpH + tnH / 2 + 11}
                  textAnchor="middle"
                  className="fill-slate-700 text-[10px] font-black"
                >
                  {fmtCount(stats.tnCount)}
                </text>
              </g>
            )}

            {/* Outer bold border */}
            <rect
              x={padLeft}
              y={padTop}
              width={sqSize}
              height={sqSize}
              fill="none"
              stroke="#330C2F"
              strokeWidth={3}
            />

            {/* Left axis label */}
            <text
              x={14}
              y={padTop + sqSize / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${padTop + sqSize / 2})`}
              className="fill-slate-500 text-[9px] font-black uppercase"
            >
              P(E | H) &amp; P(E | ¬H)
            </text>

            {/* Bottom caption */}
            <text
              x={padLeft + sqSize / 2}
              y={svgH - 12}
              textAnchor="middle"
              className="fill-slate-600 text-[10px] font-bold"
            >
              Population N = {population.toLocaleString()} · Highlighted = Evidence (E)
            </text>
          </svg>

          {/* 4-cell natural frequency breakdown */}
          <div className="w-full grid grid-cols-2 gap-2 mt-2 text-xs">
            <div className="p-2.5 rounded-neo border-2 border-brand-dark bg-[#7B287D]/10">
              <div className="flex items-center justify-between gap-1">
                <span className="font-black text-[#7B287D] text-[11px] uppercase">True Pos (H ∩ E)</span>
                <span className="font-mono font-black text-brand-dark">{fmtCount(stats.tpCount)}</span>
              </div>
              <p className="text-[10px] text-slate-600 mt-0.5">{fmtPct(stats.tpProb)} of N</p>
            </div>
            <div className="p-2.5 rounded-neo border-2 border-brand-dark bg-amber-100/70">
              <div className="flex items-center justify-between gap-1">
                <span className="font-black text-amber-900 text-[11px] uppercase">False Pos (¬H ∩ E)</span>
                <span className="font-mono font-black text-brand-dark">{fmtCount(stats.fpCount)}</span>
              </div>
              <p className="text-[10px] text-slate-600 mt-0.5">{fmtPct(stats.fpProb)} of N</p>
            </div>
            <div className="p-2.5 rounded-neo border-2 border-brand-dark/30 bg-[#F1D6FF]/35">
              <div className="flex items-center justify-between gap-1">
                <span className="font-bold text-brand-dark text-[11px] uppercase">False Neg (H ∩ ¬E)</span>
                <span className="font-mono font-bold text-slate-700">{fmtCount(stats.fnCount)}</span>
              </div>
              <p className="text-[10px] text-slate-500 mt-0.5">{fmtPct(stats.fnProb)} of N</p>
            </div>
            <div className="p-2.5 rounded-neo border-2 border-brand-dark/30 bg-slate-100">
              <div className="flex items-center justify-between gap-1">
                <span className="font-bold text-slate-700 text-[11px] uppercase">True Neg (¬H ∩ ¬E)</span>
                <span className="font-mono font-bold text-slate-700">{fmtCount(stats.tnCount)}</span>
              </div>
              <p className="text-[10px] text-slate-500 mt-0.5">{fmtPct(stats.tnProb)} of N</p>
            </div>
          </div>
        </div>

        {/* Right panel: Posterior readout + live formula + sliders */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          {/* Labels */}
          <div className="p-3 bg-slate-50 border-2 border-brand-dark/20 rounded-neo text-xs space-y-1">
            <div>
              <span className="font-black uppercase text-[#7B287D] mr-1.5">H:</span>
              <RichText text={hypothesis} />
            </div>
            <div>
              <span className="font-black uppercase text-amber-800 mr-1.5">E:</span>
              <RichText text={evidence} />
            </div>
          </div>

          {/* Posterior highlight card */}
          <div className="p-4 bg-[#F1D6FF]/60 border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-black uppercase tracking-wider text-brand-dark flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-[#7B287D]" />
                Posterior P(H | E)
              </span>
              <span className="text-2xl font-heading font-black text-[#7B287D]">
                {fmtPct(stats.posterior)}
              </span>
            </div>

            {/* Visual fraction bar: TP out of (TP + FP) */}
            <div className="mt-2.5 h-5 w-full rounded-sm border-2 border-brand-dark overflow-hidden flex bg-slate-200">
              <div
                style={{ width: `${Math.max(0, Math.min(100, stats.posterior * 100))}%` }}
                className="bg-[#7B287D] h-full transition-all duration-150"
                title={`True Positives: ${fmtCount(stats.tpCount)}`}
              />
              <div
                style={{ width: `${Math.max(0, Math.min(100, (1 - stats.posterior) * 100))}%` }}
                className="bg-amber-400 h-full transition-all duration-150"
                title={`False Positives: ${fmtCount(stats.fpCount)}`}
              />
            </div>

            <div className="mt-2.5 text-[11px] font-mono bg-white/90 border border-brand-dark/20 rounded p-2.5 space-y-1 text-brand-dark">
              <div className="font-bold">
                P(H | E) = P(H ∩ E) / [P(H ∩ E) + P(¬H ∩ E)]
              </div>
              <div>
                = ({prior.toFixed(3)} × {likelihood.toFixed(2)}) / ({prior.toFixed(3)} ×{' '}
                {likelihood.toFixed(2)} + {(1 - prior).toFixed(3)} × {falsePositive.toFixed(2)})
              </div>
              <div className="text-[#7B287D] font-black">
                = {fmtCount(stats.tpCount)} / ({fmtCount(stats.tpCount)} + {fmtCount(stats.fpCount)}) ={' '}
                {stats.posterior.toFixed(4)}
              </div>
            </div>
          </div>

          {/* Sliders */}
          {editable && (
            <div className="space-y-3 p-4 bg-white border-2 border-brand-dark rounded-neo">
              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <label htmlFor="bayes-prior" className="text-brand-dark">
                    Prior P(H)
                  </label>
                  <span className="font-mono text-[#7B287D]">{fmtPct(prior)}</span>
                </div>
                <input
                  id="bayes-prior"
                  type="range"
                  min={0.001}
                  max={0.99}
                  step={0.001}
                  value={prior}
                  onChange={(e) => setPrior(parseFloat(e.target.value))}
                  aria-label="Prior probability P(H)"
                  className="w-full accent-[#7B287D]"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <label htmlFor="bayes-likelihood" className="text-brand-dark">
                    Sensitivity / Likelihood P(E | H)
                  </label>
                  <span className="font-mono text-[#7B287D]">{fmtPct(likelihood)}</span>
                </div>
                <input
                  id="bayes-likelihood"
                  type="range"
                  min={0.01}
                  max={0.999}
                  step={0.005}
                  value={likelihood}
                  onChange={(e) => setLikelihood(parseFloat(e.target.value))}
                  aria-label="Likelihood P(E given H)"
                  className="w-full accent-[#7B287D]"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <label htmlFor="bayes-fp" className="text-brand-dark">
                    False Positive Rate P(E | ¬H)
                  </label>
                  <span className="font-mono text-amber-800">{fmtPct(falsePositive)}</span>
                </div>
                <input
                  id="bayes-fp"
                  type="range"
                  min={0.001}
                  max={0.99}
                  step={0.005}
                  value={falsePositive}
                  onChange={(e) => setFalsePositive(parseFloat(e.target.value))}
                  aria-label="False positive rate P(E given not H)"
                  className="w-full accent-amber-600"
                />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
