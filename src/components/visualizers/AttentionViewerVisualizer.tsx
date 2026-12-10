'use client';

import React, { useState, useMemo } from 'react';
import { Eye, RotateCcw, Grid, GitCommitHorizontal } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { applyCausalMask } from '@/lib/deep-learning';

export interface AttentionViewerData {
  tokens?: string[];
  weights?: number[][];
  heads?: number[][][] | null;
  causalMask?: boolean;
  instructions?: string;
}

const DEFAULT_TOKENS = ['The', 'animal', "didn't", 'cross', 'because', 'it', 'was', 'tired'];
const DEFAULT_WEIGHTS: number[][] = [
  [0.5, 0.3, 0.05, 0.05, 0.02, 0.03, 0.02, 0.03],
  [0.2, 0.5, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
  [0.05, 0.15, 0.45, 0.2, 0.05, 0.04, 0.03, 0.03],
  [0.05, 0.25, 0.2, 0.35, 0.05, 0.04, 0.03, 0.03],
  [0.04, 0.08, 0.1, 0.18, 0.4, 0.08, 0.06, 0.06],
  [0.08, 0.56, 0.04, 0.05, 0.05, 0.12, 0.04, 0.06],
  [0.03, 0.1, 0.05, 0.05, 0.07, 0.25, 0.25, 0.2],
  [0.03, 0.28, 0.04, 0.05, 0.05, 0.25, 0.1, 0.2],
];

export default function AttentionViewerVisualizer({
  data,
  title,
  className,
}: {
  data?: AttentionViewerData;
  title?: string;
  className?: string;
}) {
  const tokens =
    data?.tokens && data.tokens.length > 0 ? data.tokens : DEFAULT_TOKENS;
  const heads = useMemo<number[][][]>(() => {
    if (Array.isArray(data?.heads) && data.heads.length > 0) {
      return data.heads;
    }
    if (Array.isArray(data?.weights) && data.weights.length > 0) {
      return [data.weights];
    }
    return [DEFAULT_WEIGHTS];
  }, [data]);

  const [headIdx, setHeadIdx] = useState(0);
  const [viewMode, setViewMode] = useState<'heatmap' | 'lines'>('heatmap');
  const [causalMask, setCausalMask] = useState<boolean>(Boolean(data?.causalMask));
  const [selectedQuery, setSelectedQuery] = useState<number>(Math.min(5, tokens.length - 1));

  const safeHeadIdx = Math.min(headIdx, heads.length - 1);
  const rawMatrix = heads[safeHeadIdx] ?? DEFAULT_WEIGHTS;

  const matrix = useMemo(
    () => (causalMask ? applyCausalMask(rawMatrix) : rawMatrix),
    [rawMatrix, causalMask]
  );

  const reset = () => {
    setHeadIdx(0);
    setViewMode('heatmap');
    setCausalMask(Boolean(data?.causalMask));
    setSelectedQuery(Math.min(5, tokens.length - 1));
  };

  // Lines-view SVG dimensions
  const n = tokens.length;
  const rowH = 34;
  const linesH = Math.max(180, n * rowH + 36);
  const linesW = 420;
  const leftX = 110;
  const rightX = 310;

  return (
    <div
      className={cn(
        'bg-white border-3 border-brand-dark rounded-neo shadow-[6px_6px_0px_0px_#330C2F] overflow-hidden',
        className
      )}
    >
      {/* Header */}
      <div className="px-5 py-3.5 bg-[#A7C7E7] border-b-3 border-brand-dark flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Eye className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Self-Attention Viewer'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex border-2 border-brand-dark rounded-neo overflow-hidden bg-white">
            <button
              type="button"
              onClick={() => setViewMode('heatmap')}
              className={cn(
                'px-2.5 py-1 text-[10px] font-black uppercase flex items-center gap-1',
                viewMode === 'heatmap' ? 'bg-[#7B287D] text-white' : 'text-brand-dark'
              )}
            >
              <Grid className="w-3 h-3" /> Heat-map
            </button>
            <button
              type="button"
              onClick={() => setViewMode('lines')}
              className={cn(
                'px-2.5 py-1 text-[10px] font-black uppercase flex items-center gap-1',
                viewMode === 'lines' ? 'bg-[#7B287D] text-white' : 'text-brand-dark'
              )}
            >
              <GitCommitHorizontal className="w-3 h-3" /> Lines
            </button>
          </div>
          <button
            type="button"
            onClick={reset}
            aria-label="Reset attention viewer"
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

      {/* Multi-head tabs + Causal mask toggle */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {heads.length > 1 ? (
            heads.map((_, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => setHeadIdx(idx)}
                className={cn(
                  'px-2.5 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo',
                  safeHeadIdx === idx ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark'
                )}
              >
                Head {idx + 1}
              </button>
            ))
          ) : (
            <span className="text-[10px] font-black uppercase text-slate-500">
              Click or hover a query token to inspect weights
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={() => setCausalMask((m) => !m)}
          className={cn(
            'px-3 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo',
            causalMask ? 'bg-brand-dark text-white' : 'bg-white text-brand-dark'
          )}
          aria-pressed={causalMask}
        >
          Causal Mask: {causalMask ? 'ON' : 'OFF'}
        </button>
      </div>

      {/* Main View */}
      <div className="p-5 overflow-x-auto">
        {viewMode === 'heatmap' ? (
          <div className="inline-block min-w-full">
            <table className="mx-auto border-collapse text-xs">
              <thead>
                <tr>
                  <th className="p-1.5 text-[9px] font-black uppercase text-slate-500 text-right">
                    Query ↓ / Key →
                  </th>
                  {tokens.map((tok, j) => (
                    <th
                      key={`col-${j}`}
                      className="p-1.5 font-mono font-black text-brand-dark text-[11px] text-center"
                    >
                      {tok}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tokens.map((rowTok, i) => {
                  const isSelected = selectedQuery === i;
                  return (
                    <tr
                      key={`row-${i}`}
                      onMouseEnter={() => setSelectedQuery(i)}
                      onClick={() => setSelectedQuery(i)}
                      className={cn('cursor-pointer', isSelected && 'bg-[#F1D6FF]/35')}
                    >
                      <td
                        className={cn(
                          'p-1.5 pr-3 font-mono font-black text-right text-[11px]',
                          isSelected ? 'text-[#7B287D]' : 'text-brand-dark'
                        )}
                      >
                        {rowTok}
                      </td>
                      {tokens.map((_, j) => {
                        const isMasked = causalMask && j > i;
                        const w = matrix[i]?.[j] ?? 0;
                        return (
                          <td key={`cell-${i}-${j}`} className="p-0.5">
                            <div
                              className={cn(
                                'w-11 h-9 rounded flex items-center justify-center font-mono text-[10px] font-black border transition-transform',
                                isMasked
                                  ? 'bg-slate-200 text-slate-400 border-slate-300'
                                  : isSelected
                                    ? 'border-brand-dark'
                                    : 'border-brand-dark/20'
                              )}
                              style={
                                isMasked
                                  ? undefined
                                  : {
                                      backgroundColor: `rgba(123, 40, 125, ${Math.max(0.05, Math.min(0.95, w))})`,
                                      color: w > 0.45 ? '#FFFFFF' : '#330C2F',
                                    }
                              }
                            >
                              {isMasked ? '—' : w.toFixed(2)}
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          /* BertViz-style Lines View */
          <svg
            viewBox={`0 0 ${linesW} ${linesH}`}
            className="w-full max-w-[460px] mx-auto h-auto select-none"
            role="img"
            aria-label="Attention lines from query token to key tokens"
          >
            <text x={leftX - 10} y={16} textAnchor="end" className="fill-slate-500 text-[9px] font-black uppercase">
              Query (hover/tap)
            </text>
            <text x={rightX + 10} y={16} textAnchor="start" className="fill-slate-500 text-[9px] font-black uppercase">
              Key (attended)
            </text>

            {/* Attention lines from selectedQuery to every key j */}
            {tokens.map((_, j) => {
              const isMasked = causalMask && j > selectedQuery;
              const w = isMasked ? 0 : (matrix[selectedQuery]?.[j] ?? 0);
              if (w < 0.01) return null;
              const y1 = 36 + selectedQuery * rowH;
              const y2 = 36 + j * rowH;
              return (
                <path
                  key={`line-${j}`}
                  d={`M ${leftX},${y1} C ${(leftX + rightX) / 2},${y1} ${(leftX + rightX) / 2},${y2} ${rightX},${y2}`}
                  fill="none"
                  stroke="#7B287D"
                  strokeWidth={Math.max(1, w * 10)}
                  opacity={Math.max(0.15, Math.min(0.95, w * 1.4))}
                />
              );
            })}

            {/* Left Query Tokens + Right Key Tokens */}
            {tokens.map((tok, i) => {
              const y = 36 + i * rowH;
              const isQ = i === selectedQuery;
              const isMaskedKey = causalMask && i > selectedQuery;
              const wToKey = isMaskedKey ? 0 : (matrix[selectedQuery]?.[i] ?? 0);
              return (
                <g key={`tok-${i}`}>
                  {/* Query button */}
                  <g
                    onMouseEnter={() => setSelectedQuery(i)}
                    onClick={() => setSelectedQuery(i)}
                    className="cursor-pointer"
                  >
                    <rect
                      x={12}
                      y={y - 12}
                      width={leftX - 16}
                      height={24}
                      rx={6}
                      fill={isQ ? '#7B287D' : '#F8FAFC'}
                      stroke="#330C2F"
                      strokeWidth={isQ ? 2.5 : 1.5}
                    />
                    <text
                      x={leftX - 12}
                      y={y + 4}
                      textAnchor="end"
                      className={cn(
                        'text-[11px] font-mono font-black',
                        isQ ? 'fill-white' : 'fill-brand-dark'
                      )}
                    >
                      {tok}
                    </text>
                  </g>

                  {/* Key pill */}
                  <rect
                    x={rightX + 4}
                    y={y - 12}
                    width={linesW - rightX - 16}
                    height={24}
                    rx={6}
                    fill={
                      isMaskedKey
                        ? '#E2E8F0'
                        : `rgba(123, 40, 125, ${Math.min(0.85, wToKey * 1.2)})`
                    }
                    stroke="#330C2F"
                    strokeWidth={1.5}
                  />
                  <text
                    x={rightX + 12}
                    y={y + 4}
                    className={cn(
                      'text-[11px] font-mono font-black',
                      !isMaskedKey && wToKey > 0.4 ? 'fill-white' : 'fill-brand-dark'
                    )}
                  >
                    {tok} {!isMaskedKey ? `(${wToKey.toFixed(2)})` : ''}
                  </text>
                </g>
              );
            })}
          </svg>
        )}

        {/* Active token summary */}
        <div className="mt-3 pt-3 border-t border-brand-dark/15 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold text-slate-700">
            Query <code className="font-mono font-black text-[#7B287D]">&quot;{tokens[selectedQuery]}&quot;</code>{' '}
            attends most strongly to:{' '}
            <strong className="font-mono text-brand-dark">
              {(() => {
                const row = matrix[selectedQuery] ?? [];
                let bestJ = 0;
                let bestW = -1;
                row.forEach((w, j) => {
                  if (causalMask && j > selectedQuery) return;
                  if (w > bestW) {
                    bestW = w;
                    bestJ = j;
                  }
                });
                return `"${tokens[bestJ]}" (${bestW.toFixed(2)})`;
              })()}
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}
