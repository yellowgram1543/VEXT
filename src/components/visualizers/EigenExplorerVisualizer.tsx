'use client';

import React, { useState, useRef, useId, useMemo } from 'react';
import { RotateCcw, Sparkles, Compass, Eye, AlertTriangle } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { computeRealEigen2x2 } from '@/lib/safe-math';

export interface EigenExplorerData {
  matrix?: [[number, number], [number, number]];
  editable?: boolean;
  showEigenvectors?: 'always' | 'on-request' | 'never';
  instructions?: string;
}

const DEFAULT_MATRIX: [[number, number], [number, number]] = [
  [2, 1],
  [1, 2],
];

export default function EigenExplorerVisualizer({
  data,
  title,
  className,
}: {
  data?: EigenExplorerData;
  title?: string;
  className?: string;
}) {
  const initialMatrix = data?.matrix ?? DEFAULT_MATRIX;
  const editable = data?.editable !== false;
  const showMode = data?.showEigenvectors ?? 'on-request';

  const [matrix, setMatrix] = useState<[[number, number], [number, number]]>(() => [
    [initialMatrix[0][0], initialMatrix[0][1]],
    [initialMatrix[1][0], initialMatrix[1][1]],
  ]);
  const [angleDeg, setAngleDeg] = useState<number>(25);
  const [revealed, setRevealed] = useState(showMode === 'always');
  const [dragging, setDragging] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const markerId = useId();

  const eigen = useMemo(() => computeRealEigen2x2(matrix), [matrix]);

  const rad = (angleDeg * Math.PI) / 180;
  const vx = Math.cos(rad);
  const vy = Math.sin(rad);

  const avx = matrix[0][0] * vx + matrix[0][1] * vy;
  const avy = matrix[1][0] * vx + matrix[1][1] * vy;
  const avNorm = Math.hypot(avx, avy);
  const dot = vx * avx + vy * avy;

  // Angle between line(v) and line(Av) in degrees (0..90)
  const cosAbs = avNorm > 1e-7 ? Math.min(1, Math.abs(dot) / avNorm) : 1;
  const parallelAngleDeg = (Math.acos(cosAbs) * 180) / Math.PI;
  const isEigenHit = avNorm < 1e-5 || parallelAngleDeg < 2;
  const lambdaEst = avNorm < 1e-5 ? 0 : dot;

  const size = 400;
  const pad = 28;
  const inner = size - pad * 2;
  const extent = 4;
  const toX = (x: number) => pad + ((x + extent) / (2 * extent)) * inner;
  const toY = (y: number) => size - pad - ((y + extent) / (2 * extent)) * inner;

  const updateAngleFromPointer = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const dx = clientX - cx;
    const dy = cy - clientY; // SVG y is inverted
    let deg = (Math.atan2(dy, dx) * 180) / Math.PI;
    if (deg < 0) deg += 360;
    setAngleDeg(Math.round(deg * 2) / 2);
  };

  const handleReset = () => {
    setMatrix([
      [initialMatrix[0][0], initialMatrix[0][1]],
      [initialMatrix[1][0], initialMatrix[1][1]],
    ]);
    setAngleDeg(25);
    setRevealed(showMode === 'always');
  };

  const setEntry = (r: 0 | 1, c: 0 | 1, val: number) => {
    if (!Number.isFinite(val)) return;
    setMatrix((prev) => {
      const next: [[number, number], [number, number]] = [
        [prev[0][0], prev[0][1]],
        [prev[1][0], prev[1][1]],
      ];
      next[r][c] = Math.max(-4, Math.min(4, val));
      return next;
    });
  };

  const showLines = showMode === 'always' || (showMode === 'on-request' && revealed);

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
            <RichText text={title || 'Eigenvector Explorer'} />
          </h4>
          <p className="text-xs font-bold text-brand-dark/60">
            <RichText
              text={
                data?.instructions ||
                'Drag the unit vector $\\mathbf{v}$ around the circle until $A\\mathbf{v}$ aligns with $\\mathbf{v}$.'
              }
            />
          </p>
        </div>
        <button
          type="button"
          onClick={handleReset}
          aria-label="Reset eigenvector explorer"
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
                if (dragging) updateAngleFromPointer(e.clientX, e.clientY);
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
                  <polygon points="0 0, 9 3.5, 0 7" fill="currentColor" />
                </marker>
              </defs>

              {/* Axes */}
              <line x1={pad} y1={toY(0)} x2={size - pad} y2={toY(0)} stroke="rgba(51,12,47,0.18)" strokeWidth="1.5" />
              <line x1={toX(0)} y1={pad} x2={toX(0)} y2={size - pad} stroke="rgba(51,12,47,0.18)" strokeWidth="1.5" />

              {/* Unit circle */}
              <circle
                cx={toX(0)}
                cy={toY(0)}
                r={(1 / (2 * extent)) * inner}
                fill="none"
                stroke="rgba(51,12,47,0.22)"
                strokeWidth="1.5"
                strokeDasharray="4 4"
              />

              {/* Revealed eigendirections */}
              {showLines &&
                eigen.hasReal &&
                eigen.pairs.map((pair, idx) => (
                  <line
                    key={idx}
                    x1={toX(-pair.vector[0] * extent)}
                    y1={toY(-pair.vector[1] * extent)}
                    x2={toX(pair.vector[0] * extent)}
                    y2={toY(pair.vector[1] * extent)}
                    stroke="#16a34a"
                    strokeWidth="2"
                    strokeDasharray="6 4"
                    opacity="0.7"
                  />
                ))}

              {/* Transformed vector Av */}
              <g style={{ color: isEigenHit ? '#16a34a' : '#E07A5F' }}>
                <line
                  x1={toX(0)}
                  y1={toY(0)}
                  x2={toX(avx)}
                  y2={toY(avy)}
                  stroke="currentColor"
                  strokeWidth="3.5"
                  markerEnd={`url(#${markerId})`}
                />
                <text
                  x={toX(avx)}
                  y={toY(avy) - 10}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="bold"
                  fill="currentColor"
                >
                  Av
                </text>
              </g>

              {/* Unit vector v */}
              <g style={{ color: '#7B287D' }}>
                <line
                  x1={toX(0)}
                  y1={toY(0)}
                  x2={toX(vx)}
                  y2={toY(vy)}
                  stroke="currentColor"
                  strokeWidth="3.5"
                  markerEnd={`url(#${markerId})`}
                />
                <circle
                  cx={toX(vx)}
                  cy={toY(vy)}
                  r="9"
                  fill="#7B287D"
                  stroke="#330C2F"
                  strokeWidth="2.5"
                  className="cursor-grab active:cursor-grabbing"
                  onPointerDown={(e) => {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    setDragging(true);
                  }}
                />
                <text
                  x={toX(vx * 1.25)}
                  y={toY(vy * 1.25)}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="bold"
                  fill="#7B287D"
                >
                  v
                </text>
              </g>
            </svg>
          </div>
        </div>

        <div className="lg:col-span-2 space-y-4">
          {/* Live Eigenvector Hit Banner */}
          <div
            role="status"
            className={cn(
              'p-4 rounded-neo-sm border-3 space-y-1.5 transition-all',
              !eigen.hasReal
                ? 'bg-amber-50 border-amber-600 text-amber-950'
                : isEigenHit
                  ? 'bg-green-100 border-green-700 text-green-950 shadow-[4px_4px_0px_0px_#15803d]'
                  : 'bg-slate-50 border-brand-dark/25 text-brand-dark'
            )}
          >
            {!eigen.hasReal ? (
              <p className="text-xs font-black flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0" aria-hidden="true" />
                No real eigenvectors: this matrix rotates.
              </p>
            ) : isEigenHit ? (
              <p className="text-sm font-black flex items-center gap-2 text-green-800">
                <Sparkles className="w-4 h-4 shrink-0" aria-hidden="true" />
                Eigenvector! λ = {lambdaEst.toFixed(2)}
              </p>
            ) : (
              <p className="text-xs font-bold text-brand-dark/70">
                Angle between <code className="font-code">v</code> and{' '}
                <code className="font-code">Av</code>:{' '}
                <strong className="font-code text-brand-dark">{parallelAngleDeg.toFixed(1)}°</strong>
              </p>
            )}
            <div className="text-[11px] font-code text-brand-dark/70 pt-1">
              v = ({vx.toFixed(2)}, {vy.toFixed(2)}) → Av = ({avx.toFixed(2)}, {avy.toFixed(2)})
            </div>
          </div>

          {/* Angle slider for keyboard & touch precision */}
          <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo-sm space-y-2">
            <div className="flex justify-between text-[10px] font-black uppercase tracking-widest text-brand-dark/65">
              <label htmlFor={`eig-ang-${markerId}`}>Direction θ</label>
              <span className="font-code">{angleDeg.toFixed(1)}°</span>
            </div>
            <input
              id={`eig-ang-${markerId}`}
              type="range"
              min="0"
              max="360"
              step="0.5"
              value={angleDeg}
              onChange={(e) => setAngleDeg(parseFloat(e.target.value))}
              className="w-full h-2 accent-[#7B287D] cursor-pointer"
            />
          </div>

          {/* Matrix editor */}
          {editable && (
            <div className="p-4 bg-slate-50 border-2 border-brand-dark/25 rounded-neo-sm space-y-2">
              <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/55 block">
                Matrix A
              </span>
              <div className="grid grid-cols-2 gap-2.5">
                {(
                  [
                    [0, 0, 'a11'],
                    [0, 1, 'a12'],
                    [1, 0, 'a21'],
                    [1, 1, 'a22'],
                  ] as const
                ).map(([r, c, lbl]) => (
                  <input
                    key={lbl}
                    type="number"
                    step="0.5"
                    min="-4"
                    max="4"
                    aria-label={lbl}
                    value={matrix[r][c]}
                    onChange={(e) => setEntry(r, c, parseFloat(e.target.value))}
                    className="w-full px-2 py-1.5 bg-white border-2 border-brand-dark rounded font-code text-xs font-bold text-center"
                  />
                ))}
              </div>
            </div>
          )}

          {/* Show eigenvectors on-request */}
          {showMode === 'on-request' && (
            <button
              type="button"
              onClick={() => setRevealed((v) => !v)}
              className="w-full px-4 py-2 bg-[#F1D6FF] hover:bg-[#7B287D] hover:text-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center justify-center gap-2 transition-colors"
            >
              <Eye className="w-4 h-4" aria-hidden="true" />
              {revealed ? 'Hide eigenvectors' : 'Show eigenvectors'}
            </button>
          )}

          {showLines && eigen.hasReal && (
            <div className="p-3 bg-green-50 border-2 border-green-700 rounded-neo-sm space-y-1 font-code text-xs text-green-950">
              {eigen.pairs.map((p, idx) => (
                <div key={idx}>
                  λ{idx + 1} = <strong>{p.lambda.toFixed(2)}</strong>, v = (
                  {p.vector[0].toFixed(2)}, {p.vector[1].toFixed(2)})
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
