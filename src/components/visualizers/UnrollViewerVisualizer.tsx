'use client';

import React, { useState, useMemo, useId } from 'react';
import { Repeat, RotateCcw, ArrowLeftRight, ShieldAlert } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  type RecurrentCellKind,
  computeUnrollGradients,
} from '@/lib/deep-learning';

export interface UnrollViewerData {
  cell?: RecurrentCellKind;
  sequence?: string[];
  showGradients?: boolean;
  instructions?: string;
}

const DEFAULT_SEQ = ['the', 'cat', 'sat'];

export default function UnrollViewerVisualizer({
  data,
  title,
  className,
}: {
  data?: UnrollViewerData;
  title?: string;
  className?: string;
}) {
  const markerId = useId();
  const initCell: RecurrentCellKind = data?.cell ?? 'rnn';
  const sequence =
    data?.sequence && data.sequence.length > 0 ? data.sequence : DEFAULT_SEQ;

  const [cell, setCell] = useState<RecurrentCellKind>(initCell);
  const [unrolled, setUnrolled] = useState<boolean>(true);
  const [showGradients, setShowGradients] = useState<boolean>(Boolean(data?.showGradients));
  const [clipEnabled, setClipEnabled] = useState<boolean>(false);
  const [customDecay, setCustomDecay] = useState<number | null>(null);

  const defaultDecay = cell === 'rnn' ? 0.52 : cell === 'gru' ? 0.84 : 0.94;
  const activeDecay = customDecay ?? defaultDecay;

  const steps = useMemo(
    () =>
      computeUnrollGradients(cell, sequence, {
        decayFactor: activeDecay,
        clipThreshold: 1.0,
      }),
    [cell, sequence, activeDecay]
  );

  const reset = () => {
    setCell(initCell);
    setUnrolled(true);
    setShowGradients(Boolean(data?.showGradients));
    setClipEnabled(false);
    setCustomDecay(null);
  };

  const stepW = 132;
  const svgW = Math.max(380, sequence.length * stepW + 60);
  const svgH = 225;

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
          <Repeat className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : `Recurrent Cell Unrolling (${cell.toUpperCase()})`}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setUnrolled((u) => !u)}
            className="px-3 py-1 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo text-[10px] font-black uppercase flex items-center gap-1"
          >
            <ArrowLeftRight className="w-3 h-3" />
            {unrolled ? 'Folded View' : 'Unroll Over Time'}
          </button>
          <button
            type="button"
            onClick={reset}
            aria-label="Reset unroll viewer"
            className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100"
          >
            <RotateCcw className="w-3.5 h-3.5 text-brand-dark" />
          </button>
        </div>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      {/* Controls Bar */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center gap-3">
        <div className="flex border-2 border-brand-dark rounded-neo overflow-hidden bg-white">
          {(['rnn', 'lstm', 'gru'] as const).map((c) => (
            <button
              key={c}
              type="button"
              onClick={() => {
                setCell(c);
                setCustomDecay(null);
              }}
              className={cn(
                'px-3 py-1 text-[10px] font-black uppercase',
                cell === c ? 'bg-brand-dark text-white' : 'text-brand-dark'
              )}
            >
              {c}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => setShowGradients((g) => !g)}
          className={cn(
            'px-3 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo',
            showGradients ? 'bg-rose-600 text-white' : 'bg-white text-brand-dark'
          )}
        >
          {showGradients ? 'Gradients: ON' : 'Show Gradients (BPTT)'}
        </button>

        {showGradients && (
          <>
            <button
              type="button"
              onClick={() => setClipEnabled((c) => !c)}
              className={cn(
                'px-2.5 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo flex items-center gap-1',
                clipEnabled ? 'bg-emerald-600 text-white' : 'bg-white text-brand-dark'
              )}
            >
              <ShieldAlert className="w-3 h-3" /> Clip (≤1.0)
            </button>

            <label className="flex items-center gap-2 text-xs ml-auto">
              <span className="text-[10px] font-black uppercase text-slate-600">
                Step factor λ:
              </span>
              <input
                type="range"
                min={0.35}
                max={1.45}
                step={0.05}
                value={activeDecay}
                onChange={(e) => setCustomDecay(parseFloat(e.target.value))}
                aria-label="Gradient step multiplier lambda"
                className="w-24 accent-rose-600"
              />
              <span className="font-mono font-black text-rose-700 w-9">
                {activeDecay.toFixed(2)}
              </span>
            </label>
          </>
        )}
      </div>

      {/* Main Diagram */}
      <div className="p-5 overflow-x-auto">
        {!unrolled ? (
          /* Folded Single-Cell View */
          <div className="flex flex-col items-center gap-3 py-2">
            <svg viewBox="0 0 300 200" className="w-full max-w-[320px] h-auto" role="img" aria-label={`Folded ${cell.toUpperCase()} cell`}>
              <defs>
                <marker id={`${markerId}-fwd`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#330C2F" />
                </marker>
              </defs>

              {/* Recurrent loop */}
              <path
                d="M 205 100 C 265 100, 265 35, 150 35 C 50 35, 50 100, 92 100"
                fill="none"
                stroke="#7B287D"
                strokeWidth={3}
                markerEnd={`url(#${markerId}-fwd)`}
              />
              <text x={150} y={24} textAnchor="middle" className="fill-[#7B287D] text-[10px] font-black font-mono">
                hₜ₋₁ → hₜ {cell === 'lstm' ? '(+ cₜ₋₁ → cₜ)' : ''}
              </text>

              {/* Cell Box */}
              <rect x={95} y={70} width={110} height={60} rx={10} fill="#F1D6FF" stroke="#330C2F" strokeWidth={3} />
              <text x={150} y={96} textAnchor="middle" className="fill-brand-dark text-sm font-black">
                {cell.toUpperCase()}
              </text>
              <text x={150} y={114} textAnchor="middle" className="fill-[#7B287D] text-[9px] font-bold">
                {cell === 'lstm' ? '4 Gates + Cell' : cell === 'gru' ? '2 Gates' : 'tanh Cell'}
              </text>

              {/* Input arrow */}
              <line x1={150} y1={175} x2={150} y2={134} stroke="#330C2F" strokeWidth={2.5} markerEnd={`url(#${markerId}-fwd)`} />
              <text x={150} y={190} textAnchor="middle" className="fill-brand-dark text-xs font-mono font-black">
                xₜ (token)
              </text>
            </svg>
          </div>
        ) : (
          /* Unrolled Time-Step View */
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full h-auto min-w-[360px] mx-auto"
            role="img"
            aria-label={`Unrolled ${cell.toUpperCase()} over ${sequence.length} time steps`}
          >
            <defs>
              <marker id={`${markerId}-h`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#330C2F" />
              </marker>
              <marker id={`${markerId}-bwd`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#E11D48" />
              </marker>
            </defs>

            {steps.map((st, idx) => {
              const cx = 68 + idx * stepW;
              const cy = 96;
              const gradVal = clipEnabled ? st.clippedGradMagnitude : st.gradMagnitude;
              const arrowThick = Math.max(0.8, Math.min(7, gradVal * 4.5));

              return (
                <g key={idx}>
                  {/* LSTM Cell State Highway */}
                  {cell === 'lstm' && idx < steps.length - 1 && (
                    <line
                      x1={cx + 42}
                      y1={cy - 18}
                      x2={cx + stepW - 44}
                      y2={cy - 18}
                      stroke="#10B981"
                      strokeWidth={3}
                      strokeDasharray="5 3"
                    />
                  )}

                  {/* Forward hidden arrow h_t */}
                  {idx < steps.length - 1 && (
                    <line
                      x1={cx + 42}
                      y1={cy}
                      x2={cx + stepW - 46}
                      y2={cy}
                      stroke="#330C2F"
                      strokeWidth={2.5}
                      markerEnd={`url(#${markerId}-h)`}
                    />
                  )}

                  {/* Backward gradient arrow (BPTT) */}
                  {showGradients && idx < steps.length - 1 && (
                    <line
                      x1={cx + stepW - 44}
                      y1={cy - 36}
                      x2={cx + 46}
                      y2={cy - 36}
                      stroke="#E11D48"
                      strokeWidth={arrowThick}
                      opacity={Math.max(0.2, Math.min(1, gradVal))}
                      markerEnd={`url(#${markerId}-bwd)`}
                    />
                  )}

                  {/* Cell box */}
                  <rect
                    x={cx - 42}
                    y={cy - 28}
                    width={84}
                    height={56}
                    rx={8}
                    fill={cell === 'lstm' ? '#ECFDF5' : cell === 'gru' ? '#EFF6FF' : '#F1D6FF'}
                    stroke="#330C2F"
                    strokeWidth={2.5}
                  />
                  <text x={cx} y={cy - 4} textAnchor="middle" className="fill-brand-dark text-[11px] font-black">
                    {cell.toUpperCase()}
                  </text>
                  <text x={cx} y={cy + 14} textAnchor="middle" className="fill-slate-600 text-[9px] font-mono font-bold">
                    h_{idx + 1}
                  </text>

                  {/* Gradient norm readout above cell */}
                  {showGradients && (
                    <text
                      x={cx}
                      y={cy - 46}
                      textAnchor="middle"
                      className="fill-rose-700 text-[9px] font-mono font-black"
                    >
                      ‖∇‖={gradVal < 10 ? gradVal.toFixed(2) : gradVal.toExponential(1)}
                    </text>
                  )}

                  {/* Input token below cell */}
                  <line
                    x1={cx}
                    y1={cy + 58}
                    x2={cx}
                    y2={cy + 32}
                    stroke="#330C2F"
                    strokeWidth={2}
                    markerEnd={`url(#${markerId}-h)`}
                  />
                  <rect
                    x={cx - 32}
                    y={cy + 62}
                    width={64}
                    height={24}
                    rx={6}
                    fill="#FFFFFF"
                    stroke="#330C2F"
                    strokeWidth={2}
                  />
                  <text x={cx} y={cy + 78} textAnchor="middle" className="fill-brand-dark text-[10px] font-mono font-black">
                    &quot;{st.token}&quot;
                  </text>
                </g>
              );
            })}
          </svg>
        )}

        {/* Internal gates legend */}
        <div className="mt-3 pt-3 border-t border-brand-dark/15 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[10px] font-black uppercase text-slate-500">Cell internals:</span>
            {steps[0]?.gates.map((g) => (
              <span
                key={g}
                className="px-2 py-0.5 bg-slate-100 border border-brand-dark/25 rounded font-mono text-[10px] font-bold text-brand-dark"
              >
                {g}
              </span>
            ))}
          </div>
          {showGradients && (
            <span className="text-[11px] font-bold text-rose-800">
              {activeDecay < 0.8
                ? 'Vanishing gradient: early tokens barely update.'
                : activeDecay > 1.05
                  ? clipEnabled
                    ? 'Exploding gradient capped by clipping!'
                    : 'Exploding gradient! Try enabling Clip.'
                  : 'Stable gradient flow across time steps.'}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
