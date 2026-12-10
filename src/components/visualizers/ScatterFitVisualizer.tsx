'use client';

import React, { useState, useMemo, useRef, useId } from 'react';
import { TrendingUp, RotateCcw, Plus, Trash2 } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { computeLinearMSE, fitLinearOLS } from '@/lib/classical-ml';

export interface ScatterFitData {
  points?: Array<[number, number]>;
  fit?: 'linear';
  showResiduals?: boolean;
  draggablePoints?: boolean;
  manualLine?: {
    enabled?: boolean;
    w?: number;
    b?: number;
  };
  instructions?: string;
}

const DEFAULT_POINTS: Array<[number, number]> = [
  [1, 2.1],
  [2, 3.9],
  [3, 6.2],
];

export default function ScatterFitVisualizer({
  data,
  title,
  className,
}: {
  data?: ScatterFitData;
  title?: string;
  className?: string;
}) {
  const clipId = useId();
  const initialPoints = useMemo(
    () =>
      data?.points && data.points.length > 0
        ? data.points.map(([x, y]) => [x, y] as [number, number])
        : DEFAULT_POINTS,
    [data]
  );

  const draggable = data?.draggablePoints !== false;
  const manualEnabled = Boolean(data?.manualLine?.enabled);
  const initW = data?.manualLine?.w ?? 1;
  const initB = data?.manualLine?.b ?? 0;

  const [points, setPoints] = useState<Array<[number, number]>>(() => initialPoints);
  const [showResiduals, setShowResiduals] = useState<boolean>(data?.showResiduals !== false);
  const [manualW, setManualW] = useState<number>(initW);
  const [manualB, setManualB] = useState<number>(initB);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const ols = useMemo(() => fitLinearOLS(points), [points]);
  const manualMse = useMemo(
    () => (manualEnabled ? computeLinearMSE(points, manualW, manualB) : null),
    [manualEnabled, points, manualW, manualB]
  );

  // Compute stable plot bounds with generous padding so dragging works smoothly
  const bounds = useMemo(() => {
    const xs = initialPoints.map(([x]) => x);
    const ys = initialPoints.map(([, y]) => y);
    const minX = Math.min(...xs, 0);
    const maxX = Math.max(...xs, 4);
    const minY = Math.min(...ys, 0);
    const maxY = Math.max(...ys, 7);
    const xPad = Math.max(1, (maxX - minX) * 0.25);
    const yPad = Math.max(1.5, (maxY - minY) * 0.35);
    return {
      xMin: Math.floor(minX - xPad),
      xMax: Math.ceil(maxX + xPad),
      yMin: Math.floor(minY - yPad),
      yMax: Math.ceil(maxY + yPad),
    };
  }, [initialPoints]);

  const width = 460;
  const height = 310;
  const padL = 42;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;
  const xSpan = bounds.xMax - bounds.xMin || 1;
  const ySpan = bounds.yMax - bounds.yMin || 1;

  const toX = (x: number) => padL + ((x - bounds.xMin) / xSpan) * innerW;
  const toY = (y: number) => padT + innerH - ((y - bounds.yMin) / ySpan) * innerH;

  const clientToWorld = (clientX: number, clientY: number): [number, number] | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * width;
    const sy = ((clientY - rect.top) / rect.height) * height;
    const wx = bounds.xMin + ((sx - padL) / innerW) * xSpan;
    const wy = bounds.yMin + ((padT + innerH - sy) / innerH) * ySpan;
    return [
      Math.max(bounds.xMin, Math.min(bounds.xMax, wx)),
      Math.max(bounds.yMin, Math.min(bounds.yMax, wy)),
    ];
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragIdx === null || !draggable) return;
    const pos = clientToWorld(e.clientX, e.clientY);
    if (!pos) return;
    setPoints((prev) => prev.map((pt, i) => (i === dragIdx ? pos : pt)));
  };

  const reset = () => {
    setPoints(initialPoints);
    setManualW(initW);
    setManualB(initB);
    setSelectedIdx(null);
  };

  const addOutlier = () => {
    const xMid = (bounds.xMin + bounds.xMax) * 0.72;
    const yHigh = bounds.yMax - ySpan * 0.12;
    setPoints((prev) => [...prev, [Number(xMid.toFixed(2)), Number(yHigh.toFixed(2))]]);
  };

  const residualLineW = manualEnabled ? manualW : ols.w;
  const residualLineB = manualEnabled ? manualB : ols.b;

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
          <TrendingUp className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Least Squares Scatter Fit'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowResiduals((s) => !s)}
            className={cn(
              'px-2.5 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo',
              showResiduals ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark'
            )}
          >
            Residuals
          </button>
          {draggable && (
            <button
              type="button"
              onClick={addOutlier}
              className="px-2.5 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo bg-white text-brand-dark hover:bg-[#A7C7E7] flex items-center gap-1"
            >
              <Plus className="w-3 h-3" /> Point
            </button>
          )}
          <button
            type="button"
            onClick={reset}
            aria-label="Reset scatter fit"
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

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* SVG Plot */}
        <div className="lg:col-span-7">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo touch-none select-none"
            role="img"
            aria-label="Scatter plot with least-squares linear fit"
            onPointerMove={handlePointerMove}
            onPointerUp={() => setDragIdx(null)}
            onPointerCancel={() => setDragIdx(null)}
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={padL} y={padT} width={innerW} height={innerH} />
              </clipPath>
            </defs>

            {/* Gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const xv = bounds.xMin + t * xSpan;
              const yv = bounds.yMin + t * ySpan;
              return (
                <g key={t}>
                  <line x1={toX(xv)} y1={padT} x2={toX(xv)} y2={padT + innerH} stroke="#E2E8F0" strokeWidth={1} />
                  <line x1={padL} y1={toY(yv)} x2={padL + innerW} y2={toY(yv)} stroke="#E2E8F0" strokeWidth={1} />
                  <text x={toX(xv)} y={height - 10} textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">
                    {xv.toFixed(1)}
                  </text>
                  <text x={padL - 6} y={toY(yv) + 3} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
                    {yv.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {/* Axes */}
            <rect x={padL} y={padT} width={innerW} height={innerH} fill="none" stroke="#330C2F" strokeWidth={2} />

            <g clipPath={`url(#${clipId})`}>
              {/* Residuals */}
              {showResiduals &&
                points.map(([x, y], idx) => {
                  const yHat = residualLineW * x + residualLineB;
                  return (
                    <line
                      key={`res-${idx}`}
                      x1={toX(x)}
                      y1={toY(y)}
                      x2={toX(x)}
                      y2={toY(yHat)}
                      stroke={manualEnabled ? '#0EA5E9' : '#E07A5F'}
                      strokeWidth={2}
                      strokeDasharray="4 3"
                    />
                  );
                })}

              {/* OLS fit line */}
              <line
                x1={toX(bounds.xMin)}
                y1={toY(ols.w * bounds.xMin + ols.b)}
                x2={toX(bounds.xMax)}
                y2={toY(ols.w * bounds.xMax + ols.b)}
                stroke="#7B287D"
                strokeWidth={3}
              />

              {/* Manual line */}
              {manualEnabled && (
                <line
                  x1={toX(bounds.xMin)}
                  y1={toY(manualW * bounds.xMin + manualB)}
                  x2={toX(bounds.xMax)}
                  y2={toY(manualW * bounds.xMax + manualB)}
                  stroke="#0EA5E9"
                  strokeWidth={2.5}
                  strokeDasharray="6 4"
                />
              )}

              {/* Data points */}
              {points.map(([x, y], idx) => {
                const isSelected = selectedIdx === idx || dragIdx === idx;
                return (
                  <circle
                    key={`pt-${idx}`}
                    cx={toX(x)}
                    cy={toY(y)}
                    r={isSelected ? 8 : 6.5}
                    fill={isSelected ? '#F59E0B' : '#330C2F'}
                    stroke="#FFFFFF"
                    strokeWidth={2}
                    className={draggable ? 'cursor-grab active:cursor-grabbing' : undefined}
                    onPointerDown={(e) => {
                      if (!draggable) return;
                      e.stopPropagation();
                      svgRef.current?.setPointerCapture(e.pointerId);
                      setDragIdx(idx);
                      setSelectedIdx(idx);
                    }}
                  />
                );
              })}
            </g>
          </svg>

          {/* Touch / keyboard fallback for selected point */}
          {draggable && selectedIdx !== null && points[selectedIdx] && (
            <div className="mt-2.5 p-2.5 bg-slate-50 border-2 border-brand-dark/25 rounded-neo flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-mono font-bold text-brand-dark">
                Point #{selectedIdx + 1}: ({points[selectedIdx][0].toFixed(2)},{' '}
                {points[selectedIdx][1].toFixed(2)})
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() =>
                    setPoints((prev) =>
                      prev.map((p, i) => (i === selectedIdx ? [p[0], p[1] + 0.5] : p))
                    )
                  }
                  className="px-2 py-0.5 border border-brand-dark rounded bg-white font-bold"
                >
                  y +0.5
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setPoints((prev) =>
                      prev.map((p, i) => (i === selectedIdx ? [p[0], p[1] - 0.5] : p))
                    )
                  }
                  className="px-2 py-0.5 border border-brand-dark rounded bg-white font-bold"
                >
                  y −0.5
                </button>
                {points.length > 2 && (
                  <button
                    type="button"
                    onClick={() => {
                      setPoints((prev) => prev.filter((_, i) => i !== selectedIdx));
                      setSelectedIdx(null);
                    }}
                    aria-label="Delete selected point"
                    className="p-1 border border-red-700 rounded bg-red-50 text-red-700"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right Panel: OLS Stats + Manual Sliders */}
        <div className="lg:col-span-5 space-y-3.5">
          {/* OLS Optimal Box */}
          <div className="p-4 bg-[#F1D6FF]/55 border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-black uppercase tracking-wider text-[#7B287D]">
                Optimal Least Squares (OLS)
              </span>
              <span className="text-[10px] font-mono font-black text-brand-dark">
                R² = {ols.r2.toFixed(3)}
              </span>
            </div>
            <div className="font-mono text-sm font-black text-brand-dark">
              ŷ = {ols.w.toFixed(3)}x {ols.b >= 0 ? '+' : '−'} {Math.abs(ols.b).toFixed(3)}
            </div>
            <div className="flex items-center justify-between pt-1 border-t border-brand-dark/15 text-xs">
              <span className="font-bold text-slate-700">Optimal MSE</span>
              <span className="font-mono font-black text-[#7B287D] text-base">
                {ols.mse.toFixed(4)}
              </span>
            </div>
          </div>

          {/* Manual Line Sliders */}
          {manualEnabled && manualMse !== null && (
            <div className="p-4 bg-white border-2 border-brand-dark rounded-neo space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-black uppercase tracking-wider text-sky-700">
                  Your Manual Line
                </span>
                <span className="font-mono text-xs font-black text-sky-800">
                  MSE = {manualMse.toFixed(4)}
                </span>
              </div>

              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <span>Slope w</span>
                  <span className="font-mono text-sky-700">{manualW.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-4}
                  max={6}
                  step={0.05}
                  value={manualW}
                  onChange={(e) => setManualW(parseFloat(e.target.value))}
                  aria-label="Manual line slope w"
                  className="w-full accent-sky-600"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <span>Intercept b</span>
                  <span className="font-mono text-sky-700">{manualB.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-5}
                  max={6}
                  step={0.05}
                  value={manualB}
                  onChange={(e) => setManualB(parseFloat(e.target.value))}
                  aria-label="Manual line intercept b"
                  className="w-full accent-sky-600"
                />
              </div>

              <div className="text-[11px] font-bold text-slate-600 bg-slate-50 p-2 rounded border border-slate-200">
                Gap above OLS:{' '}
                <span className="font-mono font-black text-brand-dark">
                  +{(manualMse - ols.mse).toFixed(4)}
                </span>{' '}
                {manualMse - ols.mse < 0.02
                  ? '— right on the global minimum!'
                  : '— try dragging w and b to match OLS.'}
              </div>
            </div>
          )}

          {draggable && (
            <p className="text-[11px] text-slate-600 leading-snug">
              Drag any dot (or click <strong>+ Point</strong>) to test how a single outlier pulls the
              least-squares line.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
