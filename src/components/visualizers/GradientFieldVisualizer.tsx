'use client';

import React, { useState, useMemo, useRef, useId } from 'react';
import { RotateCcw, Navigation } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { buildGradient2D, safeEvalNumber } from '@/lib/safe-math';

export interface GradientFieldData {
  expr?: string;
  range?: {
    x: [number, number];
    y: [number, number];
  };
  show?: Array<'contours' | 'arrows'>;
  probe?: {
    x: number;
    y: number;
    draggable?: boolean;
  };
  instructions?: string;
}

/**
 * Simple marching squares returning line segments `[x1, y1, x2, y2]` for one contour level.
 */
function marchingSquares(
  grid: number[][],
  level: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number
): Array<[number, number, number, number]> {
  const ny = grid.length - 1;
  const nx = grid[0].length - 1;
  const dx = (xMax - xMin) / nx;
  const dy = (yMax - yMin) / ny;
  const segments: Array<[number, number, number, number]> = [];

  const interp = (a: number, b: number, va: number, vb: number) => {
    const denom = vb - va;
    if (Math.abs(denom) < 1e-12) return (a + b) / 2;
    const t = Math.max(0, Math.min(1, (level - va) / denom));
    return a + t * (b - a);
  };

  for (let j = 0; j < ny; j += 1) {
    const y0 = yMin + j * dy;
    const y1 = y0 + dy;
    for (let i = 0; i < nx; i += 1) {
      const x0 = xMin + i * dx;
      const x1 = x0 + dx;
      const v00 = grid[j][i];
      const v10 = grid[j][i + 1];
      const v11 = grid[j + 1][i + 1];
      const v01 = grid[j + 1][i];
      if (![v00, v10, v11, v01].every(Number.isFinite)) continue;

      const pts: Array<[number, number]> = [];
      if ((v00 < level) !== (v10 < level)) pts.push([interp(x0, x1, v00, v10), y0]);
      if ((v10 < level) !== (v11 < level)) pts.push([x1, interp(y0, y1, v10, v11)]);
      if ((v01 < level) !== (v11 < level)) pts.push([interp(x0, x1, v01, v11), y1]);
      if ((v00 < level) !== (v01 < level)) pts.push([x0, interp(y0, y1, v00, v01)]);

      if (pts.length === 2) {
        segments.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
      } else if (pts.length === 4) {
        segments.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
        segments.push([pts[2][0], pts[2][1], pts[3][0], pts[3][1]]);
      }
    }
  }
  return segments;
}

export default function GradientFieldVisualizer({
  data,
  title,
  className,
}: {
  data?: GradientFieldData;
  title?: string;
  className?: string;
}) {
  const expr = data?.expr || 'x^2 + y^2';
  const xMin = data?.range?.x?.[0] ?? -3;
  const xMax = data?.range?.x?.[1] ?? 3;
  const yMin = data?.range?.y?.[0] ?? -3;
  const yMax = data?.range?.y?.[1] ?? 3;
  const showSet = new Set(
    data?.show && data.show.length > 0 ? data.show : (['contours', 'arrows'] as const)
  );
  const initialProbe = data?.probe ?? { x: 1.5, y: 1, draggable: true };
  const draggable = initialProbe.draggable !== false;

  const [probe, setProbe] = useState<{ x: number; y: number }>({
    x: initialProbe.x,
    y: initialProbe.y,
  });
  const [dragging, setDragging] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const markerId = useId();

  const compiled = useMemo(() => buildGradient2D(expr), [expr]);

  const size = 400;
  const pad = 32;
  const inner = size - pad * 2;
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const toX = (x: number) => pad + ((x - xMin) / xSpan) * inner;
  const toY = (y: number) => size - pad - ((y - yMin) / ySpan) * inner;

  // Precompute contour line segments
  const contourPaths = useMemo(() => {
    if (!showSet.has('contours') || !compiled.f) return [];
    const res = 36;
    const grid: number[][] = [];
    let minV = Infinity;
    let maxV = -Infinity;
    for (let j = 0; j <= res; j += 1) {
      const y = yMin + (ySpan * j) / res;
      const row: number[] = [];
      for (let i = 0; i <= res; i += 1) {
        const x = xMin + (xSpan * i) / res;
        const v = safeEvalNumber(compiled.f, { x, y });
        const num = v ?? NaN;
        row.push(num);
        if (Number.isFinite(num)) {
          if (num < minV) minV = num;
          if (num > maxV) maxV = num;
        }
      }
      grid.push(row);
    }
    if (!Number.isFinite(minV) || !Number.isFinite(maxV) || maxV - minV < 1e-9) return [];

    const numLevels = 8;
    const out: Array<{ level: number; d: string; ratio: number }> = [];
    for (let k = 1; k <= numLevels; k += 1) {
      const ratio = k / (numLevels + 1);
      const level = minV + ratio * (maxV - minV);
      const segs = marchingSquares(grid, level, xMin, xMax, yMin, yMax);
      if (segs.length > 0) {
        const d = segs
          .map(
            ([x1, y1, x2, y2]) =>
              `M ${toX(x1).toFixed(1)},${toY(y1).toFixed(1)} L ${toX(x2).toFixed(1)},${toY(y2).toFixed(1)}`
          )
          .join(' ');
        out.push({ level, d, ratio });
      }
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [compiled.f, xMin, xMax, yMin, yMax, data?.show]);

  // Precompute vector field arrows
  const fieldArrows = useMemo(() => {
    if (!showSet.has('arrows') || !compiled.dfdx || !compiled.dfdy) return [];
    const steps = 9;
    const arrows: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    const maxLen = Math.min(xSpan, ySpan) / (steps * 1.4);

    for (let j = 1; j < steps; j += 1) {
      const y = yMin + (ySpan * j) / steps;
      for (let i = 1; i < steps; i += 1) {
        const x = xMin + (xSpan * i) / steps;
        const gx = safeEvalNumber(compiled.dfdx, { x, y });
        const gy = safeEvalNumber(compiled.dfdy, { x, y });
        if (gx === null || gy === null) continue;
        const mag = Math.hypot(gx, gy);
        if (mag < 1e-6) continue;
        const scale = (maxLen * Math.tanh(mag / 4)) / mag;
        arrows.push({
          x1: toX(x),
          y1: toY(y),
          x2: toX(x + gx * scale),
          y2: toY(y + gy * scale),
        });
      }
    }
    return arrows;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [compiled.dfdx, compiled.dfdy, xMin, xMax, yMin, yMax, data?.show]);

  const fVal = safeEvalNumber(compiled.f, probe);
  const gx = safeEvalNumber(compiled.dfdx, probe) ?? 0;
  const gy = safeEvalNumber(compiled.dfdy, probe) ?? 0;
  const gNorm = Math.hypot(gx, gy);

  const arrowScale = gNorm > 1e-6 ? Math.min(1.2, 0.35 + 0.25 * Math.log1p(gNorm)) / gNorm : 0;

  const updateProbeFromPointer = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const sx = ((clientX - rect.left) / rect.width) * size;
    const sy = ((clientY - rect.top) / rect.height) * size;
    const x = xMin + ((sx - pad) / inner) * xSpan;
    const y = yMin + ((size - pad - sy) / inner) * ySpan;
    const cx = Math.max(xMin, Math.min(xMax, x));
    const cy = Math.max(yMin, Math.min(yMax, y));
    setProbe({ x: Number(cx.toFixed(2)), y: Number(cy.toFixed(2)) });
  };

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
            <Navigation className="w-4 h-4 text-[#7B287D]" aria-hidden="true" />
            <RichText text={title || `Gradient Field: $f(x,y) = ${expr}$`} />
          </h4>
          {data?.instructions && (
            <p className="text-xs font-bold text-brand-dark/60">
              <RichText text={data.instructions} />
            </p>
          )}
        </div>
        <button
          type="button"
          onClick={() => setProbe({ x: initialProbe.x, y: initialProbe.y })}
          aria-label="Reset probe position"
          className="px-3 py-1.5 bg-slate-100 hover:bg-[#F1D6FF] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" /> Reset
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6 items-start">
        <div className="lg:col-span-3">
          <div className="relative aspect-square w-full max-w-[420px] mx-auto bg-slate-50 rounded-neo-sm border-2 border-brand-dark/15 overflow-hidden touch-none">
            <svg
              ref={svgRef}
              viewBox={`0 0 ${size} ${size}`}
              className="w-full h-full select-none"
              onPointerMove={(e) => {
                if (dragging && draggable) updateProbeFromPointer(e.clientX, e.clientY);
              }}
              onPointerUp={() => setDragging(false)}
              onPointerLeave={() => setDragging(false)}
            >
              <defs>
                <marker
                  id={markerId}
                  markerWidth="8"
                  markerHeight="6"
                  refX="7"
                  refY="3"
                  orient="auto"
                >
                  <polygon points="0 0, 8 3, 0 6" fill="currentColor" />
                </marker>
              </defs>

              <rect x={pad} y={pad} width={inner} height={inner} fill="white" stroke="rgba(51,12,47,0.15)" />

              {/* Axes */}
              {yMin <= 0 && yMax >= 0 && (
                <line x1={pad} y1={toY(0)} x2={size - pad} y2={toY(0)} stroke="rgba(51,12,47,0.2)" strokeWidth="1.2" />
              )}
              {xMin <= 0 && xMax >= 0 && (
                <line x1={toX(0)} y1={pad} x2={toX(0)} y2={size - pad} stroke="rgba(51,12,47,0.2)" strokeWidth="1.2" />
              )}

              {/* Contour lines */}
              {contourPaths.map((c, idx) => (
                <path
                  key={idx}
                  d={c.d}
                  fill="none"
                  stroke="#7B287D"
                  strokeWidth="1.4"
                  opacity={0.2 + 0.55 * c.ratio}
                />
              ))}

              {/* Background gradient arrows */}
              {fieldArrows.map((a, idx) => (
                <g key={idx} style={{ color: 'rgba(51, 12, 47, 0.35)' }}>
                  <line
                    x1={a.x1}
                    y1={a.y1}
                    x2={a.x2}
                    y2={a.y2}
                    stroke="currentColor"
                    strokeWidth="1.3"
                    markerEnd={`url(#${markerId})`}
                  />
                </g>
              ))}

              {/* Probe: steepest ascent (+grad) and steepest descent (-grad) */}
              {gNorm > 1e-6 && (
                <>
                  <g style={{ color: '#7B287D' }}>
                    <line
                      x1={toX(probe.x)}
                      y1={toY(probe.y)}
                      x2={toX(probe.x + gx * arrowScale)}
                      y2={toY(probe.y + gy * arrowScale)}
                      stroke="currentColor"
                      strokeWidth="3.2"
                      markerEnd={`url(#${markerId})`}
                    />
                  </g>
                  <g style={{ color: '#E07A5F' }}>
                    <line
                      x1={toX(probe.x)}
                      y1={toY(probe.y)}
                      x2={toX(probe.x - gx * arrowScale)}
                      y2={toY(probe.y - gy * arrowScale)}
                      stroke="currentColor"
                      strokeWidth="2.8"
                      strokeDasharray="5 3"
                      markerEnd={`url(#${markerId})`}
                    />
                  </g>
                </>
              )}

              <circle
                cx={toX(probe.x)}
                cy={toY(probe.y)}
                r={draggable ? 8 : 5}
                fill="#330C2F"
                stroke="#F1D6FF"
                strokeWidth="2.5"
                className={draggable ? 'cursor-grab active:cursor-grabbing' : ''}
                onPointerDown={(e) => {
                  if (!draggable) return;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDragging(true);
                }}
              />
            </svg>
          </div>
        </div>

        <div className="lg:col-span-2 space-y-4">
          <div className="p-4 bg-[#F1D6FF]/30 border-2 border-brand-dark rounded-neo-sm space-y-2 font-code text-xs">
            <div className="flex justify-between">
              <span className="font-black text-brand-dark/65">Probe (x, y)</span>
              <span className="font-black text-brand-dark">
                ({probe.x.toFixed(2)}, {probe.y.toFixed(2)})
              </span>
            </div>
            <div className="flex justify-between">
              <span className="font-black text-brand-dark/65">f(x, y)</span>
              <span className="font-black text-brand-dark">
                {fVal !== null ? fVal.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex justify-between text-[#7B287D]">
              <span className="font-black">∇f (ascent)</span>
              <span className="font-black">
                ({gx.toFixed(2)}, {gy.toFixed(2)})
              </span>
            </div>
            <div className="flex justify-between text-brand-dark">
              <span className="font-black text-brand-dark/65">||∇f||₂</span>
              <span className="font-black">{gNorm.toFixed(3)}</span>
            </div>
            <div className="flex justify-between text-[#E07A5F]">
              <span className="font-black">−∇f / ||∇f|| (descent)</span>
              <span className="font-black">
                {gNorm > 1e-6
                  ? `(${(-gx / gNorm).toFixed(2)}, ${(-gy / gNorm).toFixed(2)})`
                  : '(0, 0)'}
              </span>
            </div>
          </div>

          {draggable && (
            <div className="p-4 bg-slate-50 border-2 border-brand-dark/20 rounded-neo-sm space-y-3">
              <div>
                <div className="flex justify-between text-[10px] font-code font-bold text-brand-dark/65">
                  <label htmlFor={`gf-x-${markerId}`}>x</label>
                  <span>{probe.x.toFixed(2)}</span>
                </div>
                <input
                  id={`gf-x-${markerId}`}
                  type="range"
                  min={xMin}
                  max={xMax}
                  step="0.05"
                  value={probe.x}
                  onChange={(e) => setProbe((p) => ({ ...p, x: parseFloat(e.target.value) }))}
                  className="w-full h-1.5 accent-[#7B287D]"
                />
              </div>
              <div>
                <div className="flex justify-between text-[10px] font-code font-bold text-brand-dark/65">
                  <label htmlFor={`gf-y-${markerId}`}>y</label>
                  <span>{probe.y.toFixed(2)}</span>
                </div>
                <input
                  id={`gf-y-${markerId}`}
                  type="range"
                  min={yMin}
                  max={yMax}
                  step="0.05"
                  value={probe.y}
                  onChange={(e) => setProbe((p) => ({ ...p, y: parseFloat(e.target.value) }))}
                  className="w-full h-1.5 accent-[#7B287D]"
                />
              </div>
            </div>
          )}

          <div className="flex flex-wrap gap-3 text-[11px] font-bold text-brand-dark/75">
            <span className="flex items-center gap-1.5">
              <span className="w-3.5 h-1 bg-[#7B287D] inline-block" /> Steepest ascent (+∇f)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3.5 h-1 bg-[#E07A5F] inline-block" /> Steepest descent (−∇f)
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
