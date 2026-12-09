'use client';

import React, { useState, useRef, useId } from 'react';
import { RotateCcw, Compass, AlertTriangle } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface UnitBallData {
  norms?: Array<'1' | '2' | 'inf'>;
  pSlider?: boolean;
  vector?: {
    x: number;
    y: number;
    draggable?: boolean;
  };
  showContours?: boolean;
  instructions?: string;
}

const CONTOUR_RADII = [0.5, 1, 1.5, 2];

function sampleLpPolygon(p: number | 'inf', radius: number, samples = 160): [number, number][] {
  if (p === 'inf') {
    return [
      [radius, radius],
      [-radius, radius],
      [-radius, -radius],
      [radius, -radius],
    ];
  }
  if (p === 1) {
    return [
      [radius, 0],
      [0, radius],
      [-radius, 0],
      [0, -radius],
    ];
  }
  const pts: [number, number][] = [];
  for (let i = 0; i < samples; i += 1) {
    const theta = (2 * Math.PI * i) / samples;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    const denom = Math.pow(Math.pow(Math.abs(c), p) + Math.pow(Math.abs(s), p), 1 / p);
    const r = radius / (denom || 1);
    pts.push([r * c, r * s]);
  }
  return pts;
}

function lpNorm(x: number, y: number, p: number | 'inf'): number {
  if (p === 'inf') return Math.max(Math.abs(x), Math.abs(y));
  return Math.pow(Math.pow(Math.abs(x), p) + Math.pow(Math.abs(y), p), 1 / p);
}

export default function UnitBallVisualizer({
  data,
  title,
  className,
}: {
  data?: UnitBallData;
  title?: string;
  className?: string;
}) {
  const norms = data?.norms && data.norms.length > 0 ? data.norms : (['1', '2', 'inf'] as const);
  const showPSlider = data?.pSlider !== false;
  const showContours = Boolean(data?.showContours);
  const initialVec = data?.vector ?? { x: 0.6, y: 0.8, draggable: true };
  const draggable = initialVec.draggable !== false;

  // Slider encodes 0.5..10, plus 10.5 = infinity
  const [pRaw, setPRaw] = useState<number>(2);
  const [vec, setVec] = useState<{ x: number; y: number }>({
    x: initialVec.x,
    y: initialVec.y,
  });
  const [dragging, setDragging] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const markerId = useId();

  const pValue: number | 'inf' = pRaw > 10 ? 'inf' : pRaw;
  const isNonConvex = typeof pValue === 'number' && pValue < 1;

  const size = 400;
  const pad = 32;
  const inner = size - pad * 2;
  const extent = showContours ? 2.4 : 1.6;

  const toX = (x: number) => pad + ((x + extent) / (2 * extent)) * inner;
  const toY = (y: number) => size - pad - ((y + extent) / (2 * extent)) * inner;

  const fromClientPoint = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const sx = ((clientX - rect.left) / rect.width) * size;
    const sy = ((clientY - rect.top) / rect.height) * size;
    const x = ((sx - pad) / inner) * (2 * extent) - extent;
    const y = extent - ((sy - pad) / inner) * (2 * extent);
    const clamp = (v: number) => Math.max(-extent + 0.1, Math.min(extent - 0.1, v));
    return { x: Number(clamp(x).toFixed(2)), y: Number(clamp(y).toFixed(2)) };
  };

  const toPolyAttr = (pts: [number, number][]) =>
    pts.map(([x, y]) => `${toX(x).toFixed(1)},${toY(y).toFixed(1)}`).join(' ');

  const handleReset = () => {
    setPRaw(2);
    setVec({ x: initialVec.x, y: initialVec.y });
  };

  const l1 = lpNorm(vec.x, vec.y, 1);
  const l2 = lpNorm(vec.x, vec.y, 2);
  const linf = lpNorm(vec.x, vec.y, 'inf');
  const lp = lpNorm(vec.x, vec.y, pValue);

  const radii = showContours ? CONTOUR_RADII : [1];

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
            <Compass className="w-4 h-4 text-[#7B287D]" aria-hidden="true" />
            <RichText text={title || 'Unit Balls of Norms'} />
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
          aria-label="Reset unit ball visualizer"
          className="px-3 py-1.5 bg-slate-100 hover:bg-[#F1D6FF] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" /> Reset
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6 items-start">
        <div className="lg:col-span-3 space-y-3">
          <div className="relative aspect-square w-full max-w-[420px] mx-auto bg-slate-50 rounded-neo-sm border-2 border-brand-dark/15 overflow-hidden touch-none">
            <svg
              ref={svgRef}
              viewBox={`0 0 ${size} ${size}`}
              className="w-full h-full select-none"
              onPointerMove={(e) => {
                if (!dragging || !draggable) return;
                const pt = fromClientPoint(e.clientX, e.clientY);
                if (pt) setVec(pt);
              }}
              onPointerUp={() => setDragging(false)}
              onPointerLeave={() => setDragging(false)}
            >
              <defs>
                <marker
                  id={markerId}
                  markerWidth="9"
                  markerHeight="7"
                  refX="8"
                  refY="3.5"
                  orient="auto"
                >
                  <polygon points="0 0, 9 3.5, 0 7" fill="#330C2F" />
                </marker>
              </defs>

              {/* Axes */}
              <line
                x1={pad}
                y1={toY(0)}
                x2={size - pad}
                y2={toY(0)}
                stroke="rgba(51,12,47,0.2)"
                strokeWidth="1.5"
              />
              <line
                x1={toX(0)}
                y1={pad}
                x2={toX(0)}
                y2={size - pad}
                stroke="rgba(51,12,47,0.2)"
                strokeWidth="1.5"
              />

              {/* Tick marks at -1, 1 */}
              {[-1, 1].map((v) => (
                <React.Fragment key={v}>
                  <line
                    x1={toX(v)}
                    y1={toY(0) - 4}
                    x2={toX(v)}
                    y2={toY(0) + 4}
                    stroke="#330C2F"
                    strokeWidth="1.5"
                  />
                  <line
                    x1={toX(0) - 4}
                    y1={toY(v)}
                    x2={toX(0) + 4}
                    y2={toY(v)}
                    stroke="#330C2F"
                    strokeWidth="1.5"
                  />
                </React.Fragment>
              ))}

              {/* Reference norm unit balls */}
              {norms.includes('inf') &&
                radii.map((r) => (
                  <polygon
                    key={`inf-${r}`}
                    points={toPolyAttr(sampleLpPolygon('inf', r))}
                    fill="none"
                    stroke="#3D8BFD"
                    strokeWidth={r === 1 ? 2.5 : 1.2}
                    strokeDasharray="6 4"
                    opacity={r === 1 ? 0.9 : 0.4}
                  />
                ))}

              {norms.includes('2') &&
                radii.map((r) => (
                  <polygon
                    key={`l2-${r}`}
                    points={toPolyAttr(sampleLpPolygon(2, r))}
                    fill="none"
                    stroke="#330C2F"
                    strokeWidth={r === 1 ? 2.5 : 1.2}
                    opacity={r === 1 ? 0.85 : 0.35}
                  />
                ))}

              {norms.includes('1') &&
                radii.map((r) => (
                  <polygon
                    key={`l1-${r}`}
                    points={toPolyAttr(sampleLpPolygon(1, r))}
                    fill={r === 1 ? 'rgba(224, 122, 95, 0.08)' : 'none'}
                    stroke="#E07A5F"
                    strokeWidth={r === 1 ? 2.5 : 1.2}
                    opacity={r === 1 ? 0.95 : 0.4}
                  />
                ))}

              {/* Live p-norm ball */}
              {showPSlider &&
                radii.map((r) => (
                  <polygon
                    key={`lp-${r}`}
                    points={toPolyAttr(sampleLpPolygon(pValue, r))}
                    fill={
                      r === 1
                        ? isNonConvex
                          ? 'rgba(245, 158, 11, 0.18)'
                          : 'rgba(123, 40, 125, 0.14)'
                        : 'none'
                    }
                    stroke={isNonConvex ? '#d97706' : '#7B287D'}
                    strokeWidth={r === 1 ? 3 : 1.2}
                  />
                ))}

              {/* Draggable vector */}
              <line
                x1={toX(0)}
                y1={toY(0)}
                x2={toX(vec.x)}
                y2={toY(vec.y)}
                stroke="#330C2F"
                strokeWidth="3"
                markerEnd={`url(#${markerId})`}
              />
              <circle
                cx={toX(vec.x)}
                cy={toY(vec.y)}
                r={draggable ? 8 : 5}
                fill="#7B287D"
                stroke="#330C2F"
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

          {/* Legend */}
          <div className="flex flex-wrap justify-center gap-3 text-[11px] font-black text-brand-dark/75">
            {norms.includes('1') && (
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm bg-[#E07A5F]" /> L1 (diamond)
              </span>
            )}
            {norms.includes('2') && (
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-full bg-[#330C2F]" /> L2 (circle)
              </span>
            )}
            {norms.includes('inf') && (
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm border-2 border-dashed border-[#3D8BFD]" /> L∞ (square)
              </span>
            )}
            {showPSlider && (
              <span className="flex items-center gap-1.5">
                <span className={cn('w-3 h-3 rounded-sm', isNonConvex ? 'bg-amber-600' : 'bg-[#7B287D]')} />
                Lp (p = {pValue === 'inf' ? '∞' : pValue.toFixed(1)})
              </span>
            )}
          </div>
        </div>

        <div className="lg:col-span-2 space-y-4">
          {showPSlider && (
            <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo-sm space-y-2.5">
              <div className="flex items-center justify-between">
                <label
                  htmlFor={`ub-p-${markerId}`}
                  className="text-[10px] font-black uppercase tracking-widest text-brand-dark/65"
                >
                  Exponent p
                </label>
                <span className="px-2 py-0.5 bg-[#7B287D] text-white rounded font-code text-xs font-black">
                  p = {pValue === 'inf' ? '∞' : pValue.toFixed(1)}
                </span>
              </div>
              <input
                id={`ub-p-${markerId}`}
                type="range"
                min="0.5"
                max="10.5"
                step="0.5"
                value={pRaw}
                onChange={(e) => setPRaw(parseFloat(e.target.value))}
                className="w-full h-2 accent-[#7B287D] cursor-pointer"
              />
              <div className="flex justify-between text-[10px] font-code font-bold text-brand-dark/45">
                <span>0.5</span>
                <span>1</span>
                <span>2</span>
                <span>5</span>
                <span>∞</span>
              </div>
              {isNonConvex && (
                <div className="p-2.5 bg-amber-100 border-2 border-amber-600 rounded text-[11px] font-bold text-amber-950 flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 text-amber-700" aria-hidden="true" />
                  <span>Not a norm: not convex (p &lt; 1 fails the triangle inequality)</span>
                </div>
              )}
            </div>
          )}

          {/* Live vector readouts + keyboard-accessible sliders */}
          <div className="p-4 bg-[#F1D6FF]/25 border-2 border-brand-dark rounded-neo-sm space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
                Vector x {draggable ? '(drag point or adjust)' : ''}
              </span>
              <span className="font-code text-xs font-black text-brand-dark">
                ({vec.x.toFixed(2)}, {vec.y.toFixed(2)})
              </span>
            </div>

            {draggable && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor={`ub-x-${markerId}`} className="text-[10px] font-code font-bold text-brand-dark/60">
                    x1 = {vec.x.toFixed(2)}
                  </label>
                  <input
                    id={`ub-x-${markerId}`}
                    type="range"
                    min={(-extent + 0.1).toFixed(1)}
                    max={(extent - 0.1).toFixed(1)}
                    step="0.05"
                    value={vec.x}
                    onChange={(e) => setVec((v) => ({ ...v, x: parseFloat(e.target.value) }))}
                    className="w-full h-1.5 accent-[#330C2F]"
                  />
                </div>
                <div>
                  <label htmlFor={`ub-y-${markerId}`} className="text-[10px] font-code font-bold text-brand-dark/60">
                    x2 = {vec.y.toFixed(2)}
                  </label>
                  <input
                    id={`ub-y-${markerId}`}
                    type="range"
                    min={(-extent + 0.1).toFixed(1)}
                    max={(extent - 0.1).toFixed(1)}
                    step="0.05"
                    value={vec.y}
                    onChange={(e) => setVec((v) => ({ ...v, y: parseFloat(e.target.value) }))}
                    className="w-full h-1.5 accent-[#330C2F]"
                  />
                </div>
              </div>
            )}

            <dl className="grid grid-cols-2 gap-2 pt-2 border-t border-brand-dark/15 font-code text-xs">
              <div className="bg-white p-2 rounded border border-brand-dark/15">
                <dt className="text-[10px] text-[#E07A5F] font-black">||x||₁</dt>
                <dd className="font-black text-brand-dark">{l1.toFixed(3)}</dd>
              </div>
              <div className="bg-white p-2 rounded border border-brand-dark/15">
                <dt className="text-[10px] text-[#330C2F] font-black">||x||₂</dt>
                <dd className="font-black text-brand-dark">{l2.toFixed(3)}</dd>
              </div>
              <div className="bg-white p-2 rounded border border-brand-dark/15">
                <dt className="text-[10px] text-[#3D8BFD] font-black">||x||∞</dt>
                <dd className="font-black text-brand-dark">{linf.toFixed(3)}</dd>
              </div>
              {showPSlider && (
                <div className="bg-white p-2 rounded border border-[#7B287D]/30">
                  <dt className="text-[10px] text-[#7B287D] font-black">
                    ||x||_{pValue === 'inf' ? '∞' : pValue.toFixed(1)}
                  </dt>
                  <dd className="font-black text-brand-dark">{lp.toFixed(3)}</dd>
                </div>
              )}
            </dl>
          </div>
        </div>
      </div>
    </div>
  );
}
