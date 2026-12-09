'use client';

import React, { useState, useId, useEffect } from 'react';
import { RotateCcw, Play, Pause, AlertTriangle, Grid3X3 } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

export interface MatrixTransformVector {
  x: number;
  y: number;
  label?: string;
  color?: string;
}

export interface MatrixTransformPreset {
  label: string;
  matrix: [[number, number], [number, number]];
}

export interface MatrixTransformData {
  matrix?: [[number, number], [number, number]];
  editable?: boolean;
  show?: Array<'grid' | 'basis' | 'unit-square' | 'determinant'>;
  vectors?: MatrixTransformVector[];
  animate?: boolean;
  presets?: MatrixTransformPreset[];
  instructions?: string;
}

const DEFAULT_MATRIX: [[number, number], [number, number]] = [
  [1, 0],
  [0, 1],
];

export default function MatrixTransformVisualizer({
  data,
  title,
  className,
}: {
  data?: MatrixTransformData;
  title?: string;
  className?: string;
}) {
  const initialMatrix = data?.matrix ?? DEFAULT_MATRIX;
  const editable = data?.editable !== false;
  const showSet = new Set(
    data?.show && data.show.length > 0
      ? data.show
      : (['grid', 'basis', 'unit-square', 'determinant'] as const)
  );
  const vectors = Array.isArray(data?.vectors) ? data.vectors : [];
  const animateEnabled = data?.animate !== false;
  const presets = Array.isArray(data?.presets) ? data.presets : [];

  const [matrix, setMatrix] = useState<[[number, number], [number, number]]>(() => [
    [initialMatrix[0][0], initialMatrix[0][1]],
    [initialMatrix[1][0], initialMatrix[1][1]],
  ]);
  const [t, setT] = useState(1);
  const [playing, setPlaying] = useState(false);

  const markerId = useId();
  const clipId = useId();

  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setT((prev) => {
        const next = prev + dt * 0.65;
        if (next >= 1) {
          setPlaying(false);
          return 1;
        }
        return next;
      });
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing]);

  // Interpolated matrix M(t) = (1 - t) I + t A
  const a = (1 - t) * 1 + t * matrix[0][0];
  const b = t * matrix[0][1];
  const c = t * matrix[1][0];
  const d = (1 - t) * 1 + t * matrix[1][1];

  const det = a * d - b * c;
  const isSingular = Math.abs(det) < 1e-6;
  const isFlipped = det < -1e-6;

  const transform = (x: number, y: number): [number, number] => [a * x + b * y, c * x + d * y];

  const size = 400;
  const pad = 24;
  const inner = size - pad * 2;
  const extent = 5;
  const toX = (x: number) => pad + ((x + extent) / (2 * extent)) * inner;
  const toY = (y: number) => size - pad - ((y + extent) / (2 * extent)) * inner;

  const handleReset = () => {
    setPlaying(false);
    setMatrix([
      [initialMatrix[0][0], initialMatrix[0][1]],
      [initialMatrix[1][0], initialMatrix[1][1]],
    ]);
    setT(1);
  };

  const setEntry = (r: 0 | 1, col: 0 | 1, val: number) => {
    if (!Number.isFinite(val)) return;
    setMatrix((prev) => {
      const next: [[number, number], [number, number]] = [
        [prev[0][0], prev[0][1]],
        [prev[1][0], prev[1][1]],
      ];
      next[r][col] = Math.max(-3, Math.min(3, val));
      return next;
    });
  };

  const gridRange = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];

  const sqPts = [
    transform(0, 0),
    transform(1, 0),
    transform(1, 1),
    transform(0, 1),
  ]
    .map(([px, py]) => `${toX(px)},${toY(py)}`)
    .join(' ');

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
            <Grid3X3 className="w-4 h-4 text-[#7B287D]" aria-hidden="true" />
            <RichText text={title || '2×2 Matrix Transformation'} />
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
          aria-label="Reset matrix transformation"
          className="px-3 py-1.5 bg-slate-100 hover:bg-[#F1D6FF] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" /> Reset
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6 items-start">
        <div className="lg:col-span-3">
          <div className="relative aspect-square w-full max-w-[420px] mx-auto bg-slate-50 rounded-neo-sm border-2 border-brand-dark/15 overflow-hidden">
            <svg viewBox={`0 0 ${size} ${size}`} className="w-full h-full">
              <defs>
                <clipPath id={clipId}>
                  <rect x={pad} y={pad} width={inner} height={inner} />
                </clipPath>
                <marker
                  id={markerId}
                  markerWidth="9"
                  markerHeight="7"
                  refX="8"
                  refY="3.5"
                  orient="auto"
                >
                  <polygon points="0 0, 9 3.5, 0 7" fill="currentColor" />
                </marker>
              </defs>

              <g clipPath={`url(#${clipId})`}>
                {/* Faint original grid */}
                {showSet.has('grid') &&
                  gridRange.map((k) => (
                    <React.Fragment key={`orig-${k}`}>
                      <line
                        x1={toX(k)}
                        y1={toY(-extent)}
                        x2={toX(k)}
                        y2={toY(extent)}
                        stroke="rgba(51,12,47,0.08)"
                        strokeWidth={k === 0 ? 1.5 : 1}
                      />
                      <line
                        x1={toX(-extent)}
                        y1={toY(k)}
                        x2={toX(extent)}
                        y2={toY(k)}
                        stroke="rgba(51,12,47,0.08)"
                        strokeWidth={k === 0 ? 1.5 : 1}
                      />
                    </React.Fragment>
                  ))}

                {/* Transformed grid */}
                {showSet.has('grid') &&
                  gridRange.map((k) => {
                    const [vx1, vy1] = transform(k, -8);
                    const [vx2, vy2] = transform(k, 8);
                    const [hx1, hy1] = transform(-8, k);
                    const [hx2, hy2] = transform(8, k);
                    return (
                      <React.Fragment key={`tr-${k}`}>
                        <line
                          x1={toX(vx1)}
                          y1={toY(vy1)}
                          x2={toX(vx2)}
                          y2={toY(vy2)}
                          stroke={k === 0 ? 'rgba(51,12,47,0.45)' : 'rgba(123,40,125,0.22)'}
                          strokeWidth={k === 0 ? 2 : 1.2}
                        />
                        <line
                          x1={toX(hx1)}
                          y1={toY(hy1)}
                          x2={toX(hx2)}
                          y2={toY(hy2)}
                          stroke={k === 0 ? 'rgba(51,12,47,0.45)' : 'rgba(167,199,231,0.75)'}
                          strokeWidth={k === 0 ? 2 : 1.2}
                        />
                      </React.Fragment>
                    );
                  })}

                {/* Transformed unit square */}
                {showSet.has('unit-square') && (
                  <polygon
                    points={sqPts}
                    fill={isFlipped ? 'rgba(239, 68, 68, 0.22)' : 'rgba(241, 214, 255, 0.55)'}
                    stroke={isFlipped ? '#dc2626' : '#7B287D'}
                    strokeWidth="2"
                  />
                )}

                {/* Basis vectors e1 (col 1) and e2 (col 2) */}
                {showSet.has('basis') && (
                  <>
                    <g style={{ color: '#E07A5F' }}>
                      <line
                        x1={toX(0)}
                        y1={toY(0)}
                        x2={toX(a)}
                        y2={toY(c)}
                        stroke="currentColor"
                        strokeWidth="3.5"
                        markerEnd={`url(#${markerId})`}
                      />
                      <text
                        x={toX(a) + 8}
                        y={toY(c) - 6}
                        fontSize="11"
                        fontWeight="bold"
                        fill="currentColor"
                      >
                        Ae1
                      </text>
                    </g>
                    <g style={{ color: '#0077B6' }}>
                      <line
                        x1={toX(0)}
                        y1={toY(0)}
                        x2={toX(b)}
                        y2={toY(d)}
                        stroke="currentColor"
                        strokeWidth="3.5"
                        markerEnd={`url(#${markerId})`}
                      />
                      <text
                        x={toX(b) + 8}
                        y={toY(d) - 6}
                        fontSize="11"
                        fontWeight="bold"
                        fill="currentColor"
                      >
                        Ae2
                      </text>
                    </g>
                  </>
                )}

                {/* Custom vectors: before (dashed) and after (solid) */}
                {vectors.map((v, idx) => {
                  const [tx, ty] = transform(v.x, v.y);
                  const col = v.color || '#7B287D';
                  return (
                    <g key={idx} style={{ color: col }}>
                      <line
                        x1={toX(0)}
                        y1={toY(0)}
                        x2={toX(v.x)}
                        y2={toY(v.y)}
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeDasharray="5 4"
                        opacity="0.45"
                      />
                      <line
                        x1={toX(0)}
                        y1={toY(0)}
                        x2={toX(tx)}
                        y2={toY(ty)}
                        stroke="currentColor"
                        strokeWidth="3.5"
                        markerEnd={`url(#${markerId})`}
                      />
                      {v.label && (
                        <text
                          x={toX(tx)}
                          y={toY(ty) - 10}
                          textAnchor="middle"
                          fontSize="11"
                          fontWeight="bold"
                          fill="currentColor"
                        >
                          {v.label}&apos;
                        </text>
                      )}
                    </g>
                  );
                })}
              </g>
            </svg>
          </div>
        </div>

        <div className="lg:col-span-2 space-y-5">
          {/* Matrix Controls */}
          <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo-sm space-y-3">
            <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/55 block">
              Matrix A
            </span>
            <div className="grid grid-cols-2 gap-3">
              {(
                [
                  [0, 0, 'a11'],
                  [0, 1, 'a12'],
                  [1, 0, 'a21'],
                  [1, 1, 'a22'],
                ] as const
              ).map(([r, col, label]) => (
                <div key={label} className="space-y-1">
                  <div className="flex justify-between items-center text-[10px] font-code font-bold text-brand-dark/65">
                    <label htmlFor={`mt-${markerId}-${label}`}>{label}</label>
                    <span>{matrix[r][col].toFixed(1)}</span>
                  </div>
                  {editable ? (
                    <>
                      <input
                        id={`mt-${markerId}-${label}`}
                        type="number"
                        step="0.1"
                        min="-3"
                        max="3"
                        value={matrix[r][col]}
                        onChange={(e) => setEntry(r, col, parseFloat(e.target.value))}
                        className="w-full px-2 py-1 bg-white border-2 border-brand-dark rounded text-xs font-code font-bold text-center"
                      />
                      <input
                        type="range"
                        min="-3"
                        max="3"
                        step="0.1"
                        aria-label={`Slider for ${label}`}
                        value={matrix[r][col]}
                        onChange={(e) => setEntry(r, col, parseFloat(e.target.value))}
                        className="w-full h-1.5 accent-[#7B287D] cursor-pointer"
                      />
                    </>
                  ) : (
                    <div className="px-2 py-1.5 bg-white border-2 border-brand-dark/20 rounded text-sm font-code font-black text-center">
                      {matrix[r][col]}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* Interpolation slider t: 0 -> 1 */}
          {animateEnabled && (
            <div className="p-4 bg-slate-50 border-2 border-brand-dark/20 rounded-neo-sm space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={`mt-t-${markerId}`}
                  className="text-[10px] font-black uppercase tracking-widest text-brand-dark/60"
                >
                  Interpolate I → A (t = {t.toFixed(2)})
                </label>
                <button
                  type="button"
                  onClick={() => {
                    if (!playing && t >= 0.99) setT(0);
                    setPlaying((p) => !p);
                  }}
                  aria-label={playing ? 'Pause animation' : 'Play animation'}
                  className="px-2.5 py-1 bg-[#7B287D] text-white rounded text-[10px] font-black uppercase tracking-widest flex items-center gap-1"
                >
                  {playing ? (
                    <Pause className="w-3 h-3" aria-hidden="true" />
                  ) : (
                    <Play className="w-3 h-3 fill-white" aria-hidden="true" />
                  )}
                  {playing ? 'Pause' : 'Animate'}
                </button>
              </div>
              <input
                id={`mt-t-${markerId}`}
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={t}
                onChange={(e) => {
                  setPlaying(false);
                  setT(parseFloat(e.target.value));
                }}
                className="w-full h-2 accent-[#7B287D] cursor-pointer"
              />
            </div>
          )}

          {/* Determinant readout */}
          {showSet.has('determinant') && (
            <div
              className={cn(
                'p-4 rounded-neo-sm border-2 space-y-1',
                isSingular
                  ? 'bg-amber-50 border-amber-600 text-amber-950'
                  : isFlipped
                    ? 'bg-red-50 border-red-600 text-red-950'
                    : 'bg-[#F1D6FF]/35 border-brand-dark text-brand-dark'
              )}
            >
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-black uppercase tracking-widest">
                  Determinant (signed area)
                </span>
                <span className="font-code font-black text-sm">{det.toFixed(2)}</span>
              </div>
              {isSingular && (
                <p className="text-xs font-bold flex items-center gap-1.5 text-amber-900">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  Collapsed to a line (singular: det = 0)
                </p>
              )}
              {isFlipped && (
                <p className="text-xs font-bold flex items-center gap-1.5 text-red-800">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  Orientation flipped (det &lt; 0)
                </p>
              )}
            </div>
          )}

          {/* Presets */}
          {presets.length > 0 && (
            <div className="space-y-2">
              <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/50 block">
                Presets
              </span>
              <div className="flex flex-wrap gap-2">
                {presets.map((p, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setPlaying(false);
                      setMatrix([
                        [p.matrix[0][0], p.matrix[0][1]],
                        [p.matrix[1][0], p.matrix[1][1]],
                      ]);
                      setT(1);
                    }}
                    className="px-3 py-1.5 bg-white hover:bg-[#A7C7E7] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest shadow-[2px_2px_0px_0px_#330C2F] transition-colors"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
