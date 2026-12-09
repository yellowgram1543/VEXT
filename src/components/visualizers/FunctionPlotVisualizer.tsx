'use client';

import React, { useState, useMemo, useRef, useId } from 'react';
import { RotateCcw, TrendingUp } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  safeCompile,
  safeEvalNumber,
  evalScalarOrExpr,
  buildTaylorDerivatives,
  evalTaylorAt,
} from '@/lib/safe-math';

export interface FunctionPlotParam {
  name: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  label?: string;
}

export interface FunctionPlotCurve {
  expr: string;
  label?: string;
  color?: string;
  dashed?: boolean;
}

export interface FunctionPlotPoint {
  x: number | string;
  y: number | string;
  label?: string;
  color?: string;
}

export interface FunctionPlotData {
  x?: { min: number; max: number; label?: string };
  y?: { min: number; max: number; label?: string };
  params?: FunctionPlotParam[];
  functions?: FunctionPlotCurve[];
  points?: FunctionPlotPoint[];
  taylor?: { expr: string; at: number | string; maxOrder: number } | null;
  shadeBetween?: { f: number; from: number | string; to: number | string } | null;
  instructions?: string;
}

const DEFAULT_COLORS = ['#7B287D', '#E07A5F', '#0077B6', '#16a34a', '#330C2F'];

export default function FunctionPlotVisualizer({
  data,
  title,
  className,
}: {
  data?: FunctionPlotData;
  title?: string;
  className?: string;
}) {
  const xMin = data?.x?.min ?? -5;
  const xMax = data?.x?.max ?? 5;
  const yMin = data?.y?.min ?? -5;
  const yMax = data?.y?.max ?? 5;

  const params = useMemo(() => (Array.isArray(data?.params) ? data.params : []), [data]);
  const functions = useMemo(() => (Array.isArray(data?.functions) ? data.functions : []), [data]);
  const points = useMemo(() => (Array.isArray(data?.points) ? data.points : []), [data]);
  const taylorCfg = data?.taylor ?? null;
  const shadeCfg = data?.shadeBetween ?? null;

  const [paramValues, setParamValues] = useState<Record<string, number>>(() => {
    const init: Record<string, number> = {};
    for (const p of params) init[p.name] = p.value;
    return init;
  });
  const [taylorOrder, setTaylorOrder] = useState<number>(
    taylorCfg ? Math.min(3, taylorCfg.maxOrder) : 1
  );
  const [hoverX, setHoverX] = useState<number | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const clipId = useId();

  const compiledFns = useMemo(() => functions.map((f) => safeCompile(f.expr)), [functions]);
  const taylorDerivs = useMemo(
    () => (taylorCfg ? buildTaylorDerivatives(taylorCfg.expr, taylorCfg.maxOrder) : []),
    [taylorCfg]
  );

  const width = 500;
  const height = 340;
  const padL = 44;
  const padR = 20;
  const padT = 20;
  const padB = 36;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const toX = (x: number) => padL + ((x - xMin) / xSpan) * innerW;
  const toY = (y: number) => height - padB - ((y - yMin) / ySpan) * innerH;

  const buildPath = (evalY: (x: number) => number | null): string => {
    const samples = 240;
    const segments: string[] = [];
    let currentPts: string[] = [];
    let prevY: number | null = null;
    const yBound = ySpan * 2.5;
    const jumpLimit = ySpan * 1.4;

    for (let i = 0; i <= samples; i += 1) {
      const x = xMin + (xSpan * i) / samples;
      const y = evalY(x);
      const valid =
        y !== null &&
        y >= yMin - yBound &&
        y <= yMax + yBound &&
        (prevY === null || Math.abs(y - prevY) <= jumpLimit);

      if (valid && y !== null) {
        currentPts.push(`${toX(x).toFixed(1)},${toY(y).toFixed(1)}`);
        prevY = y;
      } else {
        if (currentPts.length >= 2) {
          segments.push(`M ${currentPts.join(' L ')}`);
        }
        currentPts = [];
        prevY = y !== null && y >= yMin - yBound && y <= yMax + yBound ? y : null;
      }
    }
    if (currentPts.length >= 2) {
      segments.push(`M ${currentPts.join(' L ')}`);
    }
    return segments.join(' ');
  };

  const curvePaths = useMemo(
    () =>
      compiledFns.map((fn) =>
        buildPath((x) => safeEvalNumber(fn, { ...paramValues, x }))
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [compiledFns, paramValues, xMin, xMax, yMin, yMax]
  );

  const taylorPath = useMemo(() => {
    if (!taylorCfg || taylorDerivs.length === 0) return '';
    const center = evalScalarOrExpr(taylorCfg.at, paramValues);
    if (center === null) return '';
    return buildPath((x) => evalTaylorAt(taylorDerivs, taylorOrder, center, x, paramValues));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taylorCfg, taylorDerivs, taylorOrder, paramValues, xMin, xMax, yMin, yMax]);

  const shadePath = useMemo(() => {
    if (!shadeCfg) return '';
    const fn = compiledFns[shadeCfg.f];
    if (!fn) return '';
    const a = evalScalarOrExpr(shadeCfg.from, paramValues);
    const b = evalScalarOrExpr(shadeCfg.to, paramValues);
    if (a === null || b === null) return '';
    const lo = Math.max(xMin, Math.min(a, b));
    const hi = Math.min(xMax, Math.max(a, b));
    if (hi <= lo) return '';
    const steps = 80;
    const pts: string[] = [];
    pts.push(`${toX(lo).toFixed(1)},${toY(0).toFixed(1)}`);
    for (let i = 0; i <= steps; i += 1) {
      const x = lo + ((hi - lo) * i) / steps;
      const y = safeEvalNumber(fn, { ...paramValues, x });
      if (y !== null) {
        pts.push(`${toX(x).toFixed(1)},${toY(y).toFixed(1)}`);
      }
    }
    pts.push(`${toX(hi).toFixed(1)},${toY(0).toFixed(1)}`);
    return pts.length >= 3 ? `M ${pts.join(' L ')} Z` : '';
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shadeCfg, compiledFns, paramValues, xMin, xMax, yMin, yMax]);

  const resolvedPoints = useMemo(() => {
    return points
      .map((pt) => {
        const px = evalScalarOrExpr(pt.x, paramValues);
        const py = evalScalarOrExpr(pt.y, paramValues);
        return px !== null && py !== null ? { ...pt, px, py } : null;
      })
      .filter((p): p is NonNullable<typeof p> => p !== null);
  }, [points, paramValues]);

  const handleReset = () => {
    const reset: Record<string, number> = {};
    for (const p of params) reset[p.name] = p.value;
    setParamValues(reset);
    if (taylorCfg) setTaylorOrder(Math.min(3, taylorCfg.maxOrder));
    setHoverX(null);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const sx = ((e.clientX - rect.left) / rect.width) * width;
    if (sx < padL || sx > width - padR) {
      setHoverX(null);
      return;
    }
    const xVal = xMin + ((sx - padL) / innerW) * xSpan;
    setHoverX(xVal);
  };

  const primaryHoverY =
    hoverX !== null && compiledFns[0]
      ? safeEvalNumber(compiledFns[0], { ...paramValues, x: hoverX })
      : null;

  return (
    <div
      className={cn(
        'my-8 bg-white border-3 border-brand-dark rounded-neo p-4 sm:p-6 shadow-[6px_6px_0px_0px_#330C2F] flex flex-col gap-5',
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b-2 border-brand-dark/10 pb-3">
        <div className="space-y-1">
          <h4 className="text-xs font-black uppercase tracking-widest text-brand-dark flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-[#7B287D]" aria-hidden="true" />
            <RichText text={title || 'Function Explorer'} />
          </h4>
          {data?.instructions && (
            <p className="text-xs font-bold text-brand-dark/60">
              <RichText text={data.instructions} />
            </p>
          )}
        </div>
        <button
          type="button"
          onClick={handleReset}
          aria-label="Reset function plot"
          className="px-3 py-1.5 bg-slate-100 hover:bg-[#F1D6FF] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" /> Reset
        </button>
      </div>

      {/* SVG Plot */}
      <div className="w-full bg-slate-50 border-2 border-brand-dark/15 rounded-neo-sm overflow-hidden">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto block"
          onPointerMove={handlePointerMove}
          onPointerLeave={() => setHoverX(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={padL} y={padT} width={innerW} height={innerH} />
            </clipPath>
          </defs>

          {/* Plot frame */}
          <rect
            x={padL}
            y={padT}
            width={innerW}
            height={innerH}
            fill="white"
            stroke="rgba(51,12,47,0.18)"
            strokeWidth="1.5"
          />

          {/* Axes if 0 in view */}
          {yMin <= 0 && yMax >= 0 && (
            <line
              x1={padL}
              y1={toY(0)}
              x2={width - padR}
              y2={toY(0)}
              stroke="rgba(51,12,47,0.3)"
              strokeWidth="1.5"
            />
          )}
          {xMin <= 0 && xMax >= 0 && (
            <line
              x1={toX(0)}
              y1={padT}
              x2={toX(0)}
              y2={height - padB}
              stroke="rgba(51,12,47,0.3)"
              strokeWidth="1.5"
            />
          )}

          {/* Clipped curves, shading, Taylor, points, hover */}
          <g clipPath={`url(#${clipId})`}>
            {shadePath && <path d={shadePath} fill="rgba(167, 199, 231, 0.45)" />}

            {curvePaths.map((d, idx) =>
              d ? (
                <path
                  key={idx}
                  d={d}
                  fill="none"
                  stroke={functions[idx]?.color || DEFAULT_COLORS[idx % DEFAULT_COLORS.length]}
                  strokeWidth="3"
                  strokeDasharray={functions[idx]?.dashed ? '7 4' : undefined}
                />
              ) : null
            )}

            {taylorPath && (
              <path
                d={taylorPath}
                fill="none"
                stroke="#16a34a"
                strokeWidth="2.5"
                strokeDasharray="6 3"
              />
            )}

            {resolvedPoints.map((pt, idx) => (
              <g key={idx}>
                <circle
                  cx={toX(pt.px)}
                  cy={toY(pt.py)}
                  r="5.5"
                  fill={pt.color || '#7B287D'}
                  stroke="#330C2F"
                  strokeWidth="2"
                />
              </g>
            ))}

            {hoverX !== null && (
              <>
                <line
                  x1={toX(hoverX)}
                  y1={padT}
                  x2={toX(hoverX)}
                  y2={height - padB}
                  stroke="#7B287D"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                {primaryHoverY !== null && (
                  <circle
                    cx={toX(hoverX)}
                    cy={toY(primaryHoverY)}
                    r="4.5"
                    fill="#330C2F"
                    stroke="white"
                    strokeWidth="2"
                  />
                )}
              </>
            )}
          </g>

          {/* Axis bounds labels */}
          <text x={padL} y={height - 12} fontSize="10" fill="#64748b" fontFamily="monospace">
            {xMin}
          </text>
          <text
            x={width - padR}
            y={height - 12}
            textAnchor="end"
            fontSize="10"
            fill="#64748b"
            fontFamily="monospace"
          >
            {xMax}
          </text>
          <text
            x={padL + innerW / 2}
            y={height - 10}
            textAnchor="middle"
            fontSize="11"
            fontWeight="bold"
            fill="#330C2F"
          >
            {data?.x?.label || 'x'}
          </text>
          <text x={8} y={padT + 10} fontSize="10" fill="#64748b" fontFamily="monospace">
            {yMax}
          </text>
          <text x={8} y={height - padB} fontSize="10" fill="#64748b" fontFamily="monospace">
            {yMin}
          </text>
          <text
            x={14}
            y={padT + innerH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="bold"
            fill="#330C2F"
            transform={`rotate(-90 14 ${padT + innerH / 2})`}
          >
            {data?.y?.label || 'f(x)'}
          </text>
        </svg>
      </div>

      {/* Legend + Hover Readout */}
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {functions.map((fn, idx) => (
            <span key={idx} className="inline-flex items-center gap-1.5 font-bold text-brand-dark">
              <span
                className="w-4 h-1 rounded inline-block"
                style={{
                  backgroundColor: fn.color || DEFAULT_COLORS[idx % DEFAULT_COLORS.length],
                }}
              />
              <RichText text={fn.label || fn.expr} />
            </span>
          ))}
          {taylorCfg && (
            <span className="inline-flex items-center gap-1.5 font-bold text-green-800">
              <span className="w-4 h-1 rounded inline-block bg-green-600" />
              Taylor (order {taylorOrder})
            </span>
          )}
        </div>
        {hoverX !== null && (
          <span className="font-code text-xs font-black bg-[#F1D6FF] px-2.5 py-1 rounded border border-brand-dark">
            x = {hoverX.toFixed(2)}
            {primaryHoverY !== null ? `, f(x) = ${primaryHoverY.toFixed(3)}` : ''}
          </span>
        )}
      </div>

      {/* Parameter & Taylor Sliders */}
      {(params.length > 0 || taylorCfg) && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t-2 border-brand-dark/10">
          {params.map((p) => (
            <div key={p.name} className="p-3 bg-slate-50 border-2 border-brand-dark/20 rounded-neo-sm space-y-1.5">
              <div className="flex justify-between text-xs font-black text-brand-dark">
                <label htmlFor={`fp-${clipId}-${p.name}`}>
                  <RichText text={p.label || p.name} />
                </label>
                <span className="font-code text-[#7B287D]">
                  {(paramValues[p.name] ?? p.value).toFixed(p.step && p.step < 1 ? 2 : 0)}
                </span>
              </div>
              <input
                id={`fp-${clipId}-${p.name}`}
                type="range"
                min={p.min}
                max={p.max}
                step={p.step ?? 0.1}
                value={paramValues[p.name] ?? p.value}
                onChange={(e) =>
                  setParamValues((prev) => ({ ...prev, [p.name]: parseFloat(e.target.value) }))
                }
                className="w-full h-2 accent-[#7B287D] cursor-pointer"
              />
            </div>
          ))}

          {taylorCfg && (
            <div className="p-3 bg-green-50 border-2 border-green-700/40 rounded-neo-sm space-y-1.5">
              <div className="flex justify-between text-xs font-black text-green-950">
                <label htmlFor={`fp-taylor-${clipId}`}>Taylor Order</label>
                <span className="font-code">{taylorOrder}</span>
              </div>
              <input
                id={`fp-taylor-${clipId}`}
                type="range"
                min={0}
                max={Math.min(10, taylorCfg.maxOrder)}
                step={1}
                value={taylorOrder}
                onChange={(e) => setTaylorOrder(parseInt(e.target.value, 10))}
                className="w-full h-2 accent-green-700 cursor-pointer"
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
