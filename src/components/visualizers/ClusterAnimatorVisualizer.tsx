'use client';

import React, { useState, useMemo, useEffect } from 'react';
import { Play, Pause, StepForward, RotateCcw, Shuffle, Orbit } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  type ClusterAlgorithm,
  type ClusterDatasetKind,
  generateClusterPoints,
  runGmmEmHistory,
  runKMeansHistory,
} from '@/lib/clustering';

export interface ClusterAnimatorData {
  algorithm?: ClusterAlgorithm;
  k?: number;
  dataset?: ClusterDatasetKind;
  seed?: number;
  init?: 'random' | 'kmeans++';
  showInertia?: boolean;
  instructions?: string;
}

const CLUSTER_COLORS: Array<[number, number, number]> = [
  [123, 40, 125], // #7B287D purple
  [14, 165, 233], // #0EA5E9 sky
  [16, 185, 129], // #10B981 emerald
  [245, 158, 11], // #F59E0B amber
  [239, 68, 68],  // #EF4444 red
  [99, 102, 241], // #6366F1 indigo
];

function rgbCss(rgb: [number, number, number]): string {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function blendResponsibilities(resp: number[]): string {
  let r = 0;
  let g = 0;
  let b = 0;
  for (let c = 0; c < resp.length; c += 1) {
    const col = CLUSTER_COLORS[c % CLUSTER_COLORS.length];
    r += resp[c] * col[0];
    g += resp[c] * col[1];
    b += resp[c] * col[2];
  }
  return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

export default function ClusterAnimatorVisualizer({
  data,
  title,
  className,
}: {
  data?: ClusterAnimatorData;
  title?: string;
  className?: string;
}) {
  const algorithm: ClusterAlgorithm = data?.algorithm ?? 'kmeans';
  const initK = Math.max(2, Math.min(6, Math.round(data?.k ?? 3)));
  const dataset: ClusterDatasetKind = data?.dataset ?? 'blobs';
  const baseSeed = data?.seed ?? 4;
  const initMethod = data?.init ?? 'random';
  const showInertia = data?.showInertia !== false;

  const [k, setK] = useState(initK);
  const [initSeedOffset, setInitSeedOffset] = useState(0);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  const points = useMemo(
    () => generateClusterPoints(dataset, initK, baseSeed, 120),
    [dataset, initK, baseSeed]
  );

  const frames = useMemo(() => {
    const seed = baseSeed + initSeedOffset * 13;
    return algorithm === 'gmm-em'
      ? runGmmEmHistory({ points, k, seed, init: initMethod, maxIter: 18 })
      : runKMeansHistory({ points, k, seed, init: initMethod, maxIter: 18 });
  }, [algorithm, points, k, baseSeed, initSeedOffset, initMethod]);

  const maxIdx = Math.max(0, frames.length - 1);
  const safeIdx = Math.min(frameIdx, maxIdx);
  const current = frames[safeIdx];

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      setFrameIdx((idx) => {
        if (idx >= maxIdx) {
          setPlaying(false);
          return maxIdx;
        }
        const next = idx + 1;
        if (next >= maxIdx) setPlaying(false);
        return next;
      });
    }, 550);
    return () => window.clearTimeout(timer);
  }, [playing, safeIdx, maxIdx]);

  // Compute plot bounds from points
  const bounds = useMemo(() => {
    const xs = points.map(([x]) => x);
    const ys = points.map(([, y]) => y);
    const lo = Math.min(...xs, ...ys, -2.5) - 0.6;
    const hi = Math.max(...xs, ...ys, 2.5) + 0.6;
    return { lo, hi };
  }, [points]);

  const size = 360;
  const pad = 24;
  const inner = size - pad * 2;
  const span = bounds.hi - bounds.lo || 1;
  const toX = (x: number) => pad + ((x - bounds.lo) / span) * inner;
  const toY = (y: number) => size - pad - ((y - bounds.lo) / span) * inner;

  // Metric (Inertia / Log-Likelihood) chart
  const mW = 320;
  const mH = 160;
  const mPadL = 42;
  const mPadR = 14;
  const mPadT = 16;
  const mPadB = 26;
  const mInnerW = mW - mPadL - mPadR;
  const mInnerH = mH - mPadT - mPadB;

  const metricVals = frames.map((f) => f.metric);
  const mMin = Math.min(...metricVals);
  const mMax = Math.max(...metricVals);
  const toMX = (i: number) => mPadL + (i / Math.max(1, maxIdx)) * mInnerW;
  const toMY = (v: number) =>
    mPadT + mInnerH - ((v - mMin) / (mMax - mMin || 1)) * mInnerH;

  const metricPath = frames
    .map((f, i) => `${i === 0 ? 'M' : 'L'} ${toMX(i).toFixed(1)},${toMY(f.metric).toFixed(1)}`)
    .join(' ');

  const phaseLabel =
    current?.phase === 'init'
      ? 'Initialize'
      : current?.phase === 'assign'
        ? algorithm === 'gmm-em'
          ? 'E-Step (Responsibilities)'
          : 'Assign Points'
        : algorithm === 'gmm-em'
          ? 'M-Step (Update Gaussians)'
          : 'Update Centroids';

  const reset = () => {
    setPlaying(false);
    setK(initK);
    setInitSeedOffset(0);
    setFrameIdx(0);
  };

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
          <Orbit className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title
              ? <RichText text={title} />
              : algorithm === 'gmm-em'
                ? 'GMM–EM Clustering Animator'
                : 'K-Means Clustering Animator'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setInitSeedOffset((s) => s + 1);
              setFrameIdx(0);
            }}
            className="px-2.5 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo bg-white hover:bg-[#F1D6FF] flex items-center gap-1"
          >
            <Shuffle className="w-3 h-3" /> Re-seed
          </button>
          <button
            type="button"
            onClick={reset}
            aria-label="Reset cluster animator"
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

      {/* Playback controls */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center gap-2.5">
        <button
          type="button"
          onClick={() => {
            if (safeIdx >= maxIdx) setFrameIdx(0);
            setPlaying((p) => !p);
          }}
          className="px-3.5 py-1.5 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo font-heading font-black text-xs uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {playing ? 'Pause' : safeIdx >= maxIdx ? 'Replay' : 'Play'}
        </button>

        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            setFrameIdx((idx) => Math.min(maxIdx, idx + 1));
          }}
          aria-label="Step clustering forward"
          className="px-2.5 py-1.5 bg-white text-brand-dark border-2 border-brand-dark rounded-neo text-xs font-black flex items-center gap-1 hover:bg-[#F1D6FF]"
        >
          <StepForward className="w-3.5 h-3.5" /> Step
        </button>

        <span className="px-2.5 py-1 bg-[#F1D6FF] border-2 border-brand-dark rounded-neo text-[10px] font-black uppercase text-brand-dark">
          Iter {current?.iteration ?? 0} · {phaseLabel}
        </span>

        <div className="ml-auto flex items-center gap-2 text-xs font-bold">
          <span>k =</span>
          {[2, 3, 4, 5].map((kv) => (
            <button
              key={kv}
              type="button"
              onClick={() => {
                setPlaying(false);
                setK(kv);
                setFrameIdx(0);
              }}
              className={cn(
                'w-7 h-7 border-2 border-brand-dark rounded-neo font-mono font-black text-xs',
                k === kv ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark'
              )}
            >
              {kv}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Scatter + Centroids / Ellipses */}
        <div className="lg:col-span-7 flex flex-col items-center">
          <svg
            viewBox={`0 0 ${size} ${size}`}
            className="w-full max-w-[380px] h-auto bg-white border-2 border-brand-dark rounded-neo"
            role="img"
            aria-label={`${algorithm} clustering visualization at iteration ${current?.iteration ?? 0}`}
          >
            <rect x={pad} y={pad} width={inner} height={inner} fill="#FAFAFC" stroke="#330C2F" strokeWidth={2} />

            {/* GMM covariance ellipses */}
            {current?.ellipses?.map((el, cIdx) => {
              const col = rgbCss(CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length]);
              const d1 =
                el.k1
                  .map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)},${toY(y).toFixed(1)}`)
                  .join(' ') + ' Z';
              const d2 =
                el.k2
                  .map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)},${toY(y).toFixed(1)}`)
                  .join(' ') + ' Z';
              return (
                <g key={`el-${cIdx}`}>
                  <path d={d2} fill={col} fillOpacity={0.08} stroke={col} strokeWidth={1.3} strokeDasharray="4 4" />
                  <path d={d1} fill={col} fillOpacity={0.14} stroke={col} strokeWidth={2} />
                </g>
              );
            })}

            {/* Data points */}
            {points.map(([x, y], idx) => {
              const asgn = current?.assignments[idx] ?? -1;
              const resp = current?.responsibilities?.[idx];
              const fill = resp
                ? blendResponsibilities(resp)
                : asgn >= 0
                  ? rgbCss(CLUSTER_COLORS[asgn % CLUSTER_COLORS.length])
                  : '#94A3B8';
              return (
                <circle
                  key={`p-${idx}`}
                  cx={toX(x)}
                  cy={toY(y)}
                  r={4.2}
                  fill={fill}
                  fillOpacity={0.85}
                  stroke="#330C2F"
                  strokeWidth={0.8}
                />
              );
            })}

            {/* Cluster centers */}
            {current?.centers.map(([cx, cy], cIdx) => {
              const col = rgbCss(CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length]);
              const px = toX(cx);
              const py = toY(cy);
              return (
                <g key={`c-${cIdx}`} transform={`translate(${px}, ${py})`}>
                  <rect
                    x={-7}
                    y={-7}
                    width={14}
                    height={14}
                    transform="rotate(45)"
                    fill={col}
                    stroke="#330C2F"
                    strokeWidth={2.5}
                  />
                  <circle r={2.5} fill="#FFFFFF" />
                </g>
              );
            })}
          </svg>
        </div>

        {/* Right: Metric Curve + Info */}
        <div className="lg:col-span-5 space-y-4">
          <div className="p-4 bg-[#F1D6FF]/50 border-2 border-brand-dark rounded-neo">
            <div className="text-[10px] font-black uppercase tracking-wider text-[#7B287D]">
              {algorithm === 'gmm-em' ? 'Log-Likelihood (higher is better)' : 'Inertia / SSE (lower is better)'}
            </div>
            <div className="font-mono font-black text-2xl text-brand-dark mt-0.5">
              {current ? current.metric.toFixed(2) : '—'}
            </div>
            <div className="text-[11px] text-slate-600 mt-1">
              Init: <span className="font-mono font-bold">{initMethod}</span> · Seed{' '}
              <span className="font-mono font-bold">{baseSeed + initSeedOffset * 13}</span>
            </div>
          </div>

          {showInertia && (
            <div>
              <div className="text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1">
                {algorithm === 'gmm-em' ? 'Log-Likelihood per Step' : 'Inertia per Step'}
              </div>
              <svg
                viewBox={`0 0 ${mW} ${mH}`}
                className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
                role="img"
                aria-label="Clustering objective chart"
              >
                <line x1={mPadL} y1={mPadT + mInnerH} x2={mW - mPadR} y2={mPadT + mInnerH} stroke="#330C2F" strokeWidth={1.5} />
                <line x1={mPadL} y1={mPadT} x2={mPadL} y2={mPadT + mInnerH} stroke="#330C2F" strokeWidth={1.5} />
                <path d={metricPath} fill="none" stroke="#7B287D" strokeWidth={2.5} />
                {current && (
                  <circle
                    cx={toMX(safeIdx)}
                    cy={toMY(current.metric)}
                    r={5}
                    fill="#F59E0B"
                    stroke="#330C2F"
                    strokeWidth={2}
                  />
                )}
                <text x={mPadL - 5} y={mPadT + 4} textAnchor="end" className="fill-slate-400 text-[8px] font-mono">
                  {mMax.toFixed(0)}
                </text>
                <text x={mPadL - 5} y={mPadT + mInnerH} textAnchor="end" className="fill-slate-400 text-[8px] font-mono">
                  {mMin.toFixed(0)}
                </text>
              </svg>
            </div>
          )}

          <p className="text-[11px] text-slate-600 leading-snug">
            Click <strong>Re-seed</strong> to see how different random starting centers can converge
            to different local optima.
          </p>
        </div>
      </div>
    </div>
  );
}
