'use client';

import React, { useState, useMemo } from 'react';
import { BarChart3, RotateCcw, Dices, Sparkles } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  DISTRIBUTIONS_1D,
  type Distribution1DName,
  type DistributionName,
  buildHistogram,
  normal2DEllipsePoints,
  sample1D,
  sampleCLTMeans,
  sampleNormal2D,
  sanitizeNormal2D,
} from '@/lib/probability-lab';

export interface DistributionLabData {
  distribution?: DistributionName;
  params?: Record<string, unknown>;
  editable?: string[];
  sample?: {
    enabled?: boolean;
    maxN?: number;
    seed?: number;
  };
  show?: Array<'pdf' | 'cdf' | 'histogram' | 'mean'>;
  clt?: boolean;
  instructions?: string;
}

function getInitial1DParams(
  dist: Distribution1DName,
  raw?: Record<string, unknown>
): Record<string, number> {
  const spec = DISTRIBUTIONS_1D[dist];
  const out: Record<string, number> = {};
  for (const p of spec.paramSpecs) {
    const val = raw?.[p.key];
    out[p.key] = typeof val === 'number' && Number.isFinite(val) ? val : p.defaultValue;
  }
  return out;
}

function getInitial2DParams(raw?: Record<string, unknown>) {
  const muRaw = Array.isArray(raw?.mu) ? raw.mu : [0, 0];
  const covRaw = Array.isArray(raw?.cov) ? raw.cov : [
    [1, 0.5],
    [0.5, 1],
  ];
  const s11 = Number((covRaw[0] as number[] | undefined)?.[0] ?? 1);
  const s12 = Number((covRaw[0] as number[] | undefined)?.[1] ?? 0);
  const s22 = Number((covRaw[1] as number[] | undefined)?.[1] ?? 1);
  const sx = Math.sqrt(Math.max(0.05, s11));
  const sy = Math.sqrt(Math.max(0.05, s22));
  const rho = Math.max(-0.95, Math.min(0.95, s12 / (sx * sy || 1)));
  return {
    mux: Number(muRaw[0] ?? 0),
    muy: Number(muRaw[1] ?? 0),
    sx,
    sy,
    rho,
  };
}

export default function DistributionLabVisualizer({
  data,
  title,
  className,
}: {
  data?: DistributionLabData;
  title?: string;
  className?: string;
}) {
  const distName: DistributionName = data?.distribution ?? 'normal';
  const is2D = distName === 'normal2d';
  const sampleEnabled = data?.sample?.enabled !== false;
  const maxN = Math.max(20, Math.min(10000, Math.round(data?.sample?.maxN ?? 2000)));
  const baseSeed = data?.sample?.seed ?? 42;
  const showSet = new Set(
    data?.show && data.show.length > 0
      ? data.show
      : (['pdf', 'histogram', 'mean'] as const)
  );
  const showCdfPanel = showSet.has('cdf') && !is2D;
  const cltEnabled = Boolean(data?.clt) && !is2D;

  // 1D state
  const dist1D: Distribution1DName = is2D ? 'normal' : distName;
  const spec1D = DISTRIBUTIONS_1D[dist1D];
  const [params1D, setParams1D] = useState<Record<string, number>>(() =>
    getInitial1DParams(dist1D, data?.params)
  );

  // 2D state
  const [params2D, setParams2D] = useState(() => getInitial2DParams(data?.params));

  // Sampling & CLT state
  const [sampleCount, setSampleCount] = useState<number>(sampleEnabled ? Math.min(400, maxN) : 0);
  const [seedOffset, setSeedOffset] = useState(0);
  const [viewMode, setViewMode] = useState<'distribution' | 'clt'>(cltEnabled ? 'clt' : 'distribution');
  const [cltN, setCltN] = useState(10);

  const editableKeys = useMemo(() => {
    if (data?.editable && data.editable.length > 0) return new Set(data.editable);
    return new Set(is2D ? ['mu', 'cov'] : spec1D.paramSpecs.map((p) => p.key));
  }, [data, is2D, spec1D.paramSpecs]);

  const reset = () => {
    setParams1D(getInitial1DParams(dist1D, data?.params));
    setParams2D(getInitial2DParams(data?.params));
    setSampleCount(sampleEnabled ? Math.min(400, maxN) : 0);
    setSeedOffset(0);
    setCltN(10);
  };

  // --- 1D computations ---
  const [xMin, xMax] = useMemo(() => spec1D.domain(params1D), [spec1D, params1D]);
  const trueMean = useMemo(() => spec1D.mean(params1D), [spec1D, params1D]);
  const trueVar = useMemo(() => spec1D.variance(params1D), [spec1D, params1D]);
  const trueStd = Math.sqrt(Math.max(0, trueVar));

  const samples1D = useMemo(() => {
    if (is2D || !sampleEnabled || sampleCount <= 0) return [];
    return sample1D(dist1D, params1D, sampleCount, baseSeed + seedOffset);
  }, [is2D, sampleEnabled, sampleCount, dist1D, params1D, baseSeed, seedOffset]);

  const sampleMean1D = useMemo(() => {
    if (samples1D.length === 0) return null;
    return samples1D.reduce((a, b) => a + b, 0) / samples1D.length;
  }, [samples1D]);

  const histogram1D = useMemo(() => {
    if (is2D || !showSet.has('histogram') || samples1D.length === 0) return [];
    return buildHistogram(samples1D, xMin, xMax, spec1D.isDiscrete, 26);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [is2D, samples1D, xMin, xMax, spec1D.isDiscrete, data?.show]);

  // CLT computations
  const cltMeans = useMemo(() => {
    if (!cltEnabled || viewMode !== 'clt') return [];
    return sampleCLTMeans(dist1D, params1D, cltN, 600, baseSeed + seedOffset);
  }, [cltEnabled, viewMode, dist1D, params1D, cltN, baseSeed, seedOffset]);

  const cltSe = trueStd / Math.sqrt(Math.max(1, cltN));
  const cltXMin = trueMean - Math.max(0.25, 4 * cltSe);
  const cltXMax = trueMean + Math.max(0.25, 4 * cltSe);
  const cltHist = useMemo(() => {
    if (cltMeans.length === 0) return [];
    return buildHistogram(cltMeans, cltXMin, cltXMax, false, 24);
  }, [cltMeans, cltXMin, cltXMax]);

  // --- 2D computations ---
  const normal2DData = useMemo(() => {
    if (!is2D) return null;
    const cov: [[number, number], [number, number]] = [
      [params2D.sx * params2D.sx, params2D.rho * params2D.sx * params2D.sy],
      [params2D.rho * params2D.sx * params2D.sy, params2D.sy * params2D.sy],
    ];
    const p = { mu: [params2D.mux, params2D.muy] as [number, number], cov };
    const sanitized = sanitizeNormal2D(p);
    const pts = sampleEnabled && sampleCount > 0
      ? sampleNormal2D(p, Math.min(sampleCount, 1200), baseSeed + seedOffset)
      : [];
    const ellipses = [1, 2, 3].map((k) => ({
      k,
      points: normal2DEllipsePoints(p, k, 72),
    }));
    return { sanitized, pts, ellipses };
  }, [is2D, params2D, sampleEnabled, sampleCount, baseSeed, seedOffset]);

  // SVG rendering dimensions for 1D plot
  const plotW = 500;
  const plotH = 240;
  const padL = 42;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const innerW = plotW - padL - padR;
  const innerH = plotH - padT - padB;

  const render1DChart = () => {
    const isCltView = cltEnabled && viewMode === 'clt';
    const lo = isCltView ? cltXMin : xMin;
    const hi = isCltView ? cltXMax : xMax;
    const span = hi - lo || 1;
    const toX = (x: number) => padL + ((x - lo) / span) * innerW;

    const curvePts: Array<[number, number]> = [];
    const discretePts: Array<{ k: number; p: number }> = [];
    let maxY = 0.05;

    if (isCltView) {
      for (const b of cltHist) if (b.density > maxY) maxY = b.density;
      const steps = 160;
      for (let i = 0; i <= steps; i += 1) {
        const x = lo + (span * i) / steps;
        const y = DISTRIBUTIONS_1D.normal.pdf(x, { mu: trueMean, sigma: Math.max(0.02, cltSe) });
        if (Number.isFinite(y)) {
          curvePts.push([x, y]);
          if (y > maxY) maxY = y;
        }
      }
    } else {
      for (const b of histogram1D) if (b.density > maxY) maxY = b.density;
      if (showSet.has('pdf')) {
        if (spec1D.isDiscrete) {
          const kStart = Math.max(0, Math.ceil(lo));
          const kEnd = Math.floor(hi);
          for (let k = kStart; k <= kEnd; k += 1) {
            const p = spec1D.pdf(k, params1D);
            discretePts.push({ k, p });
            if (p > maxY) maxY = p;
          }
        } else {
          const steps = 180;
          for (let i = 0; i <= steps; i += 1) {
            const x = lo + (span * i) / steps;
            const y = spec1D.pdf(x, params1D);
            if (Number.isFinite(y) && y < 50) {
              curvePts.push([x, y]);
              if (y > maxY) maxY = y;
            }
          }
        }
      }
    }

    const yMaxPlot = maxY * 1.15;
    const toY = (y: number) => padT + innerH - (Math.min(y, yMaxPlot) / yMaxPlot) * innerH;
    const activeHist = isCltView ? cltHist : histogram1D;

    const curvePath =
      curvePts.length > 1
        ? curvePts
            .map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)},${toY(y).toFixed(1)}`)
            .join(' ')
        : '';

    const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => lo + t * span);

    return (
      <svg
        viewBox={`0 0 ${plotW} ${plotH}`}
        className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
        role="img"
        aria-label={isCltView ? `CLT sample mean distribution for ${spec1D.label}` : `${spec1D.label} plot`}
      >
        {/* Horizontal gridlines */}
        {[0.25, 0.5, 0.75, 1].map((frac) => {
          const yVal = frac * yMaxPlot;
          const py = toY(yVal);
          return (
            <g key={frac}>
              <line x1={padL} y1={py} x2={plotW - padR} y2={py} stroke="#E2E8F0" strokeWidth={1} />
              <text x={padL - 6} y={py + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                {yVal.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Axes */}
        <line x1={padL} y1={padT + innerH} x2={plotW - padR} y2={padT + innerH} stroke="#330C2F" strokeWidth={2} />
        <line x1={padL} y1={padT} x2={padL} y2={padT + innerH} stroke="#330C2F" strokeWidth={2} />

        {/* Histogram bars */}
        {activeHist.map((b, i) => {
          const bx0 = toX(b.x0);
          const bx1 = toX(b.x1);
          const by = toY(b.density);
          const h = Math.max(0, padT + innerH - by);
          return (
            <rect
              key={i}
              x={bx0}
              y={by}
              width={Math.max(1, bx1 - bx0 - 1)}
              height={h}
              fill="#A7C7E7"
              fillOpacity={0.7}
              stroke="#330C2F"
              strokeWidth={0.8}
            />
          );
        })}

        {/* Continuous PDF curve */}
        {curvePath && (
          <path d={curvePath} fill="none" stroke="#7B287D" strokeWidth={3} strokeLinejoin="round" />
        )}

        {/* Discrete PMF stems & dots */}
        {discretePts.map(({ k, p }) => {
          const cx = toX(k);
          const cy = toY(p);
          return (
            <g key={k}>
              <line x1={cx} y1={padT + innerH} x2={cx} y2={cy} stroke="#7B287D" strokeWidth={2.5} />
              <circle cx={cx} cy={cy} r={4.5} fill="#7B287D" stroke="#330C2F" strokeWidth={1.5} />
            </g>
          );
        })}

        {/* True mean line */}
        {showSet.has('mean') && trueMean >= lo && trueMean <= hi && (
          <g>
            <line
              x1={toX(trueMean)}
              y1={padT}
              x2={toX(trueMean)}
              y2={padT + innerH}
              stroke="#330C2F"
              strokeWidth={2}
              strokeDasharray="5 4"
            />
            <text
              x={toX(trueMean) + 4}
              y={padT + 11}
              className="fill-brand-dark text-[9px] font-black"
            >
              μ={trueMean.toFixed(2)}
            </text>
          </g>
        )}

        {/* Sample mean line */}
        {!isCltView && showSet.has('mean') && sampleMean1D !== null && sampleMean1D >= lo && sampleMean1D <= hi && (
          <line
            x1={toX(sampleMean1D)}
            y1={padT}
            x2={toX(sampleMean1D)}
            y2={padT + innerH}
            stroke="#0EA5E9"
            strokeWidth={2}
            strokeDasharray="2 3"
          />
        )}

        {/* X tick labels */}
        {ticks.map((t, idx) => (
          <text
            key={idx}
            x={toX(t)}
            y={plotH - 12}
            textAnchor="middle"
            className="fill-slate-600 text-[9px] font-mono font-bold"
          >
            {spec1D.isDiscrete && !isCltView ? Math.round(t) : t.toFixed(1)}
          </text>
        ))}
      </svg>
    );
  };

  const renderCdfChart = () => {
    const span = xMax - xMin || 1;
    const toX = (x: number) => padL + ((x - xMin) / span) * innerW;
    const cdfH = 120;
    const cPadT = 12;
    const cPadB = 26;
    const cInnerH = cdfH - cPadT - cPadB;
    const toY = (y: number) => cPadT + cInnerH - Math.max(0, Math.min(1, y)) * cInnerH;

    const pts: Array<[number, number]> = [];
    const steps = 160;
    for (let i = 0; i <= steps; i += 1) {
      const x = xMin + (span * i) / steps;
      pts.push([x, spec1D.cdf(x, params1D)]);
    }
    const d = pts
      .map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)},${toY(y).toFixed(1)}`)
      .join(' ');

    return (
      <div className="mt-3">
        <div className="text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1">
          Cumulative Distribution Function F(x) = P(X ≤ x)
        </div>
        <svg
          viewBox={`0 0 ${plotW} ${cdfH}`}
          className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
          role="img"
          aria-label={`${spec1D.label} cumulative distribution function`}
        >
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <line x1={padL} y1={toY(v)} x2={plotW - padR} y2={toY(v)} stroke="#E2E8F0" strokeWidth={1} />
              <text x={padL - 6} y={toY(v) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                {v.toFixed(1)}
              </text>
            </g>
          ))}
          <line x1={padL} y1={cPadT + cInnerH} x2={plotW - padR} y2={cPadT + cInnerH} stroke="#330C2F" strokeWidth={1.5} />
          <path d={d} fill="none" stroke="#10B981" strokeWidth={2.5} />
        </svg>
      </div>
    );
  };

  const render2DChart = () => {
    if (!normal2DData) return null;
    const size = 340;
    const p = 30;
    const inner = size - p * 2;
    const maxSigma = Math.max(params2D.sx, params2D.sy, 1);
    const halfSpan = Math.max(4, 3.6 * maxSigma);
    const xLo = params2D.mux - halfSpan;
    const xHi = params2D.mux + halfSpan;
    const yLo = params2D.muy - halfSpan;
    const yHi = params2D.muy + halfSpan;
    const toX = (x: number) => p + ((x - xLo) / (xHi - xLo)) * inner;
    const toY = (y: number) => size - p - ((y - yLo) / (yHi - yLo)) * inner;

    return (
      <svg
        viewBox={`0 0 ${size} ${size}`}
        className="w-full max-w-[360px] mx-auto h-auto bg-white border-2 border-brand-dark rounded-neo"
        role="img"
        aria-label="2D Normal distribution contours and samples"
      >
        {/* Origin axes if visible */}
        {0 >= xLo && 0 <= xHi && (
          <line x1={toX(0)} y1={p} x2={toX(0)} y2={size - p} stroke="#CBD5E1" strokeWidth={1} />
        )}
        {0 >= yLo && 0 <= yHi && (
          <line x1={p} y1={toY(0)} x2={size - p} y2={toY(0)} stroke="#CBD5E1" strokeWidth={1} />
        )}

        {/* Scatter samples */}
        {normal2DData.pts.map(([x, y], idx) => (
          <circle
            key={idx}
            cx={toX(x)}
            cy={toY(y)}
            r={2.2}
            fill="#A7C7E7"
            fillOpacity={0.75}
            stroke="#330C2F"
            strokeWidth={0.4}
          />
        ))}

        {/* 1σ, 2σ, 3σ ellipses */}
        {normal2DData.ellipses.map(({ k, points }) => {
          const d =
            points
              .map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)},${toY(y).toFixed(1)}`)
              .join(' ') + ' Z';
          return (
            <path
              key={k}
              d={d}
              fill="none"
              stroke="#7B287D"
              strokeWidth={k === 1 ? 2.5 : k === 2 ? 2 : 1.3}
              strokeDasharray={k === 3 ? '4 4' : undefined}
              opacity={k === 1 ? 1 : k === 2 ? 0.75 : 0.45}
            />
          );
        })}

        {/* Mean marker */}
        <circle
          cx={toX(params2D.mux)}
          cy={toY(params2D.muy)}
          r={4.5}
          fill="#7B287D"
          stroke="#330C2F"
          strokeWidth={2}
        />

        <text x={size / 2} y={size - 8} textAnchor="middle" className="fill-slate-600 text-[10px] font-mono font-bold">
          1σ / 2σ / 3σ contours · ρ = {normal2DData.sanitized.rho.toFixed(2)}
        </text>
      </svg>
    );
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
          <BarChart3 className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : is2D ? '2D Normal Distribution' : spec1D.label}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {cltEnabled && (
            <div className="flex border-2 border-brand-dark rounded-neo overflow-hidden bg-white">
              <button
                type="button"
                onClick={() => setViewMode('distribution')}
                className={cn(
                  'px-2.5 py-1 text-[10px] font-black uppercase',
                  viewMode === 'distribution' ? 'bg-[#7B287D] text-white' : 'text-brand-dark'
                )}
              >
                PDF
              </button>
              <button
                type="button"
                onClick={() => setViewMode('clt')}
                className={cn(
                  'px-2.5 py-1 text-[10px] font-black uppercase flex items-center gap-1',
                  viewMode === 'clt' ? 'bg-[#7B287D] text-white' : 'text-brand-dark'
                )}
              >
                <Sparkles className="w-3 h-3" /> CLT
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={reset}
            aria-label="Reset distribution parameters"
            className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100 transition-colors"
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

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Main Plot */}
        <div className="lg:col-span-8">
          {is2D ? render2DChart() : render1DChart()}
          {showCdfPanel && viewMode === 'distribution' && renderCdfChart()}

          {/* Stats bar */}
          <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            {is2D ? (
              <>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">Mean μ</div>
                  <div className="font-mono font-black text-brand-dark">
                    ({params2D.mux.toFixed(1)}, {params2D.muy.toFixed(1)})
                  </div>
                </div>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">Std (σx, σy)</div>
                  <div className="font-mono font-black text-brand-dark">
                    ({params2D.sx.toFixed(2)}, {params2D.sy.toFixed(2)})
                  </div>
                </div>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">Correlation ρ</div>
                  <div className="font-mono font-black text-[#7B287D]">
                    {params2D.rho.toFixed(2)}
                  </div>
                </div>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">Samples</div>
                  <div className="font-mono font-black text-brand-dark">
                    {normal2DData?.pts.length ?? 0}
                  </div>
                </div>
              </>
            ) : (
              <>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">True Mean μ</div>
                  <div className="font-mono font-black text-brand-dark">{trueMean.toFixed(3)}</div>
                </div>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">
                    {viewMode === 'clt' ? 'SE (σ/√n)' : 'Std Dev σ'}
                  </div>
                  <div className="font-mono font-black text-[#7B287D]">
                    {(viewMode === 'clt' ? cltSe : trueStd).toFixed(3)}
                  </div>
                </div>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">Variance σ²</div>
                  <div className="font-mono font-black text-brand-dark">{trueVar.toFixed(3)}</div>
                </div>
                <div className="p-2 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
                  <div className="text-[10px] uppercase font-bold text-slate-500">Sample Mean x̄</div>
                  <div className="font-mono font-black text-sky-700">
                    {sampleMean1D !== null ? sampleMean1D.toFixed(3) : '—'}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Right Controls */}
        <div className="lg:col-span-4 space-y-4">
          {/* Distribution parameter sliders */}
          <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo space-y-3">
            <div className="text-[10px] font-black uppercase tracking-wider text-slate-600">
              Parameters
            </div>

            {is2D ? (
              <>
                {editableKeys.has('mu') && (
                  <>
                    <div>
                      <div className="flex justify-between text-xs font-bold">
                        <span>μx</span>
                        <span className="font-mono text-[#7B287D]">{params2D.mux.toFixed(1)}</span>
                      </div>
                      <input
                        type="range"
                        min={-3}
                        max={3}
                        step={0.1}
                        value={params2D.mux}
                        onChange={(e) => setParams2D((p) => ({ ...p, mux: parseFloat(e.target.value) }))}
                        aria-label="Mean x"
                        className="w-full accent-[#7B287D]"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-xs font-bold">
                        <span>μy</span>
                        <span className="font-mono text-[#7B287D]">{params2D.muy.toFixed(1)}</span>
                      </div>
                      <input
                        type="range"
                        min={-3}
                        max={3}
                        step={0.1}
                        value={params2D.muy}
                        onChange={(e) => setParams2D((p) => ({ ...p, muy: parseFloat(e.target.value) }))}
                        aria-label="Mean y"
                        className="w-full accent-[#7B287D]"
                      />
                    </div>
                  </>
                )}
                {editableKeys.has('cov') && (
                  <>
                    <div>
                      <div className="flex justify-between text-xs font-bold">
                        <span>σx</span>
                        <span className="font-mono text-[#7B287D]">{params2D.sx.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.3}
                        max={2.5}
                        step={0.05}
                        value={params2D.sx}
                        onChange={(e) => setParams2D((p) => ({ ...p, sx: parseFloat(e.target.value) }))}
                        aria-label="Standard deviation x"
                        className="w-full accent-[#7B287D]"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-xs font-bold">
                        <span>σy</span>
                        <span className="font-mono text-[#7B287D]">{params2D.sy.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.3}
                        max={2.5}
                        step={0.05}
                        value={params2D.sy}
                        onChange={(e) => setParams2D((p) => ({ ...p, sy: parseFloat(e.target.value) }))}
                        aria-label="Standard deviation y"
                        className="w-full accent-[#7B287D]"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-xs font-bold">
                        <span>Correlation ρ</span>
                        <span className="font-mono text-[#7B287D]">{params2D.rho.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={-0.9}
                        max={0.9}
                        step={0.05}
                        value={params2D.rho}
                        onChange={(e) => setParams2D((p) => ({ ...p, rho: parseFloat(e.target.value) }))}
                        aria-label="Correlation rho"
                        className="w-full accent-[#7B287D]"
                      />
                    </div>
                  </>
                )}
              </>
            ) : (
              spec1D.paramSpecs
                .filter((p) => editableKeys.has(p.key))
                .map((p) => {
                  const val = params1D[p.key] ?? p.defaultValue;
                  return (
                    <div key={p.key}>
                      <div className="flex justify-between text-xs font-bold mb-1">
                        <span>{p.label}</span>
                        <span className="font-mono text-[#7B287D]">
                          {p.step >= 1 ? Math.round(val) : val.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={p.min}
                        max={p.max}
                        step={p.step}
                        value={val}
                        onChange={(e) =>
                          setParams1D((prev) => ({ ...prev, [p.key]: parseFloat(e.target.value) }))
                        }
                        aria-label={`Parameter ${p.label}`}
                        className="w-full accent-[#7B287D]"
                      />
                    </div>
                  );
                })
            )}
          </div>

          {/* CLT controls */}
          {cltEnabled && viewMode === 'clt' && (
            <div className="p-4 bg-[#F1D6FF]/50 border-2 border-brand-dark rounded-neo space-y-2">
              <div className="flex justify-between text-xs font-black text-brand-dark">
                <span>CLT Batch Size n</span>
                <span className="font-mono text-[#7B287D]">n = {cltN}</span>
              </div>
              <input
                type="range"
                min={1}
                max={50}
                step={1}
                value={cltN}
                onChange={(e) => setCltN(parseInt(e.target.value, 10))}
                aria-label="CLT sample size n"
                className="w-full accent-[#7B287D]"
              />
              <p className="text-[11px] text-slate-700 leading-snug">
                600 sample means of size <strong>{cltN}</strong> compared to{' '}
                <span className="font-mono">N(μ, σ²/n)</span>.
              </p>
            </div>
          )}

          {/* Sampling controls */}
          {sampleEnabled && viewMode === 'distribution' && (
            <div className="p-4 bg-white border-2 border-brand-dark rounded-neo space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-black uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
                  <Dices className="w-3.5 h-3.5 text-[#7B287D]" />
                  Sample n
                </span>
                <span className="font-mono text-xs font-black text-brand-dark">
                  n = {sampleCount}
                </span>
              </div>

              <input
                type="range"
                min={0}
                max={maxN}
                step={Math.max(10, Math.round(maxN / 100))}
                value={sampleCount}
                onChange={(e) => setSampleCount(parseInt(e.target.value, 10))}
                aria-label="Number of samples n"
                className="w-full accent-[#7B287D]"
              />

              <div className="flex flex-wrap gap-1.5">
                {[0, 25, 100, 500, maxN]
                  .filter((v, idx, arr) => v <= maxN && arr.indexOf(v) === idx)
                  .map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setSampleCount(preset)}
                      className={cn(
                        'px-2 py-1 text-[10px] font-black border-2 border-brand-dark rounded-neo transition-colors',
                        sampleCount === preset
                          ? 'bg-[#7B287D] text-white'
                          : 'bg-slate-50 text-brand-dark hover:bg-[#F1D6FF]'
                      )}
                    >
                      {preset === 0 ? 'Clear' : `n=${preset}`}
                    </button>
                  ))}
                <button
                  type="button"
                  onClick={() => setSeedOffset((s) => s + 1)}
                  className="px-2 py-1 text-[10px] font-black border-2 border-brand-dark rounded-neo bg-[#A7C7E7]/60 text-brand-dark hover:bg-[#A7C7E7]"
                >
                  Resample
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
