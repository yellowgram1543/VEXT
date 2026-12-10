'use client';

import React, { useState, useMemo, useRef, useId } from 'react';
import { Compass, RotateCcw, CheckCircle2 } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { buildGradient2D, safeEvalNumber } from '@/lib/safe-math';
import {
  computeLinearContourLevels,
  gradientParallelism,
  marchingSquares,
  projectOntoZeroLevel,
  sampleScalarGrid,
} from '@/lib/marching-squares';

export interface ConstraintPlotData {
  objective?: string;
  constraint?: string;
  range?: {
    x: [number, number];
    y: [number, number];
  };
  showGradients?: boolean;
  instructions?: string;
}

export default function ConstraintPlotVisualizer({
  data,
  title,
  className,
}: {
  data?: ConstraintPlotData;
  title?: string;
  className?: string;
}) {
  const objExpr = data?.objective || 'x*y';
  const conExpr = data?.constraint || '2*x + 2*y - 20';
  const xMin = data?.range?.x?.[0] ?? 0;
  const xMax = data?.range?.x?.[1] ?? 10;
  const yMin = data?.range?.y?.[0] ?? 0;
  const yMax = data?.range?.y?.[1] ?? 10;
  const showGradients = data?.showGradients !== false;

  const svgRef = useRef<SVGSVGElement | null>(null);
  const markerId = useId();
  const [dragging, setDragging] = useState(false);

  const objCompiled = useMemo(() => buildGradient2D(objExpr), [objExpr]);
  const conCompiled = useMemo(() => buildGradient2D(conExpr), [conExpr]);

  const evalF = useMemo(
    () => (x: number, y: number) => safeEvalNumber(objCompiled.f, { x, y }),
    [objCompiled.f]
  );
  const evalFx = useMemo(
    () => (x: number, y: number) => safeEvalNumber(objCompiled.dfdx, { x, y }),
    [objCompiled.dfdx]
  );
  const evalFy = useMemo(
    () => (x: number, y: number) => safeEvalNumber(objCompiled.dfdy, { x, y }),
    [objCompiled.dfdy]
  );
  const evalG = useMemo(
    () => (x: number, y: number) => safeEvalNumber(conCompiled.f, { x, y }),
    [conCompiled.f]
  );
  const evalGx = useMemo(
    () => (x: number, y: number) => safeEvalNumber(conCompiled.dfdx, { x, y }),
    [conCompiled.dfdx]
  );
  const evalGy = useMemo(
    () => (x: number, y: number) => safeEvalNumber(conCompiled.dfdy, { x, y }),
    [conCompiled.dfdy]
  );

  const size = 400;
  const pad = 34;
  const inner = size - pad * 2;
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const toX = (x: number) => pad + ((x - xMin) / xSpan) * inner;
  const toY = (y: number) => size - pad - ((y - yMin) / ySpan) * inner;

  // Sample objective & constraint grids once
  const { fGrid, fLevels, gSegments, curveSamples, initialPoint } = useMemo(() => {
    const fSampled = sampleScalarGrid(evalF, xMin, xMax, yMin, yMax, 40);
    const gSampled = sampleScalarGrid(evalG, xMin, xMax, yMin, yMax, 44);
    const levels = computeLinearContourLevels(fSampled.minV, fSampled.maxV, 10);
    const segs = marchingSquares(gSampled.grid, 0, xMin, xMax, yMin, yMax);

    // Collect midpoints along g = 0 and sort by angle/position for smooth keyboard slider traversal
    const rawPts: Array<{ x: number; y: number }> = segs.map(([x1, y1, x2, y2]) => ({
      x: (x1 + x2) / 2,
      y: (y1 + y2) / 2,
    }));

    // Order samples using nearest-neighbor walk starting from leftmost point
    const ordered: Array<{ x: number; y: number }> = [];
    if (rawPts.length > 0) {
      const remaining = [...rawPts];
      remaining.sort((a, b) => a.x - b.x || a.y - b.y);
      let current = remaining.shift()!;
      ordered.push(current);
      while (remaining.length > 0) {
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let i = 0; i < remaining.length; i += 1) {
          const d = Math.hypot(remaining[i].x - current.x, remaining[i].y - current.y);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
          }
        }
        current = remaining.splice(bestIdx, 1)[0];
        ordered.push(current);
      }
    }

    // Pick a good starting point ~25% along the constraint (so learner can drag to the optimum)
    let init = { x: (xMin + xMax) / 2, y: (yMin + yMax) / 2 };
    if (ordered.length > 0) {
      const pick = ordered[Math.floor(ordered.length * 0.25)];
      const proj = projectOntoZeroLevel(
        pick.x,
        pick.y,
        evalG,
        evalGx,
        evalGy,
        [xMin, xMax],
        [yMin, yMax]
      );
      init = { x: proj.x, y: proj.y };
    }

    return {
      fGrid: fSampled.grid,
      fLevels: levels,
      gSegments: segs,
      curveSamples: ordered,
      initialPoint: init,
    };
  }, [evalF, evalG, evalGx, evalGy, xMin, xMax, yMin, yMax]);

  const [point, setPoint] = useState<{ x: number; y: number }>(() => initialPoint);
  const [sliderIdx, setSliderIdx] = useState<number>(() =>
    Math.floor(curveSamples.length * 0.25)
  );

  // Evaluate objective, gradients, and Lagrange condition at current point
  const metrics = useMemo(() => {
    const fv = evalF(point.x, point.y);
    const gv = evalG(point.x, point.y);
    const fx = evalFx(point.x, point.y) ?? 0;
    const fy = evalFy(point.x, point.y) ?? 0;
    const gx = evalGx(point.x, point.y) ?? 0;
    const gy = evalGy(point.x, point.y) ?? 0;
    const par = gradientParallelism(fx, fy, gx, gy);
    return { fv, gv, fx, fy, gx, gy, ...par };
  }, [point, evalF, evalG, evalFx, evalFy, evalGx, evalGy]);

  // Precompute SVG contour paths for f
  const fContourPaths = useMemo(() => {
    return fLevels
      .map((level, idx) => {
        const segs = marchingSquares(fGrid, level, xMin, xMax, yMin, yMax);
        if (segs.length === 0) return null;
        const d = segs
          .map(
            ([x1, y1, x2, y2]) =>
              `M ${toX(x1).toFixed(1)},${toY(y1).toFixed(1)} L ${toX(x2).toFixed(1)},${toY(y2).toFixed(1)}`
          )
          .join(' ');
        return { level, d, ratio: (idx + 1) / (fLevels.length + 1) };
      })
      .filter((item): item is { level: number; d: string; ratio: number } => item !== null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fGrid, fLevels, xMin, xMax, yMin, yMax]);

  // Dynamic contour passing through the current point's f(x, y)
  const activeContourD = useMemo(() => {
    if (metrics.fv === null) return '';
    const segs = marchingSquares(fGrid, metrics.fv, xMin, xMax, yMin, yMax);
    return segs
      .map(
        ([x1, y1, x2, y2]) =>
          `M ${toX(x1).toFixed(1)},${toY(y1).toFixed(1)} L ${toX(x2).toFixed(1)},${toY(y2).toFixed(1)}`
      )
      .join(' ');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fGrid, metrics.fv, xMin, xMax, yMin, yMax]);

  // Constraint curve g = 0 path
  const constraintPathD = useMemo(() => {
    return gSegments
      .map(
        ([x1, y1, x2, y2]) =>
          `M ${toX(x1).toFixed(1)},${toY(y1).toFixed(1)} L ${toX(x2).toFixed(1)},${toY(y2).toFixed(1)}`
      )
      .join(' ');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gSegments, xMin, xMax, yMin, yMax]);

  const movePointToClient = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * size;
    const sy = ((clientY - rect.top) / rect.height) * size;
    const wx = xMin + ((sx - pad) / inner) * xSpan;
    const wy = yMin + ((size - pad - sy) / inner) * ySpan;

    // First snap to nearest curve sample if far, then Newton-project onto g = 0
    let seedX = wx;
    let seedY = wy;
    if (curveSamples.length > 0) {
      let best = curveSamples[0];
      let bestD = Infinity;
      let bestI = 0;
      for (let i = 0; i < curveSamples.length; i += 1) {
        const d = Math.hypot(curveSamples[i].x - wx, curveSamples[i].y - wy);
        if (d < bestD) {
          bestD = d;
          best = curveSamples[i];
          bestI = i;
        }
      }
      seedX = best.x;
      seedY = best.y;
      setSliderIdx(bestI);
    }

    const proj = projectOntoZeroLevel(
      seedX,
      seedY,
      evalG,
      evalGx,
      evalGy,
      [xMin, xMax],
      [yMin, yMax]
    );
    setPoint({ x: proj.x, y: proj.y });
  };

  const handleSliderChange = (idx: number) => {
    setSliderIdx(idx);
    const sample = curveSamples[idx];
    if (!sample) return;
    const proj = projectOntoZeroLevel(
      sample.x,
      sample.y,
      evalG,
      evalGx,
      evalGy,
      [xMin, xMax],
      [yMin, yMax]
    );
    setPoint({ x: proj.x, y: proj.y });
  };

  // Arrow scaling in pixel space so both gradients are cleanly visible
  const arrowLenPx = 52;
  const fNorm = Math.hypot(metrics.fx, metrics.fy);
  const gNorm = Math.hypot(metrics.gx, metrics.gy);
  const px = toX(point.x);
  const py = toY(point.y);

  const fArrowEnd =
    fNorm > 1e-9
      ? {
          x: px + (metrics.fx / fNorm) * arrowLenPx,
          y: py - (metrics.fy / fNorm) * arrowLenPx,
        }
      : null;

  const gArrowEnd =
    gNorm > 1e-9
      ? {
          x: px + (metrics.gx / gNorm) * arrowLenPx,
          y: py - (metrics.gy / gNorm) * arrowLenPx,
        }
      : null;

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
          <Compass className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Constrained Optimization (Lagrange)'}
          </span>
        </div>
        <button
          type="button"
          onClick={() => {
            setPoint(initialPoint);
            setSliderIdx(Math.floor(curveSamples.length * 0.25));
          }}
          aria-label="Reset point on constraint"
          className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5 text-brand-dark" />
        </button>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Interactive Contour Plot */}
        <div className="lg:col-span-7 flex flex-col items-center">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${size} ${size}`}
            className="w-full max-w-[400px] h-auto bg-white border-2 border-brand-dark rounded-neo touch-none cursor-crosshair select-none"
            role="img"
            aria-label={`Constrained optimization contours of ${objExpr} subject to ${conExpr} = 0`}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
              movePointToClient(e.clientX, e.clientY);
            }}
            onPointerMove={(e) => {
              if (!dragging) return;
              movePointToClient(e.clientX, e.clientY);
            }}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
          >
            <defs>
              <marker
                id={`${markerId}-f`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#10B981" />
              </marker>
              <marker
                id={`${markerId}-g`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#7B287D" />
              </marker>
            </defs>

            {/* Light grid & box */}
            <rect
              x={pad}
              y={pad}
              width={inner}
              height={inner}
              fill="#FAFAFC"
              stroke="#330C2F"
              strokeWidth={2}
            />

            {/* Objective contours */}
            {fContourPaths.map((c, idx) => (
              <path
                key={idx}
                d={c.d}
                fill="none"
                stroke="#A7C7E7"
                strokeWidth={1.4}
                opacity={0.55 + c.ratio * 0.45}
              />
            ))}

            {/* Current level curve f(x, y) = f(p) */}
            {activeContourD && (
              <path
                d={activeContourD}
                fill="none"
                stroke={metrics.isParallel ? '#10B981' : '#0EA5E9'}
                strokeWidth={2.5}
                strokeDasharray="6 4"
              />
            )}

            {/* Constraint curve g(x, y) = 0 */}
            {constraintPathD && (
              <path
                d={constraintPathD}
                fill="none"
                stroke="#330C2F"
                strokeWidth={3.5}
                strokeLinecap="round"
              />
            )}

            {/* Gradients at point */}
            {showGradients && fArrowEnd && (
              <g>
                <line
                  x1={px}
                  y1={py}
                  x2={fArrowEnd.x}
                  y2={fArrowEnd.y}
                  stroke="#10B981"
                  strokeWidth={3}
                  markerEnd={`url(#${markerId}-f)`}
                />
                <text
                  x={fArrowEnd.x + 5}
                  y={fArrowEnd.y - 4}
                  className="fill-emerald-700 text-[10px] font-black"
                >
                  ∇f
                </text>
              </g>
            )}
            {showGradients && gArrowEnd && (
              <g>
                <line
                  x1={px}
                  y1={py}
                  x2={gArrowEnd.x}
                  y2={gArrowEnd.y}
                  stroke="#7B287D"
                  strokeWidth={3}
                  markerEnd={`url(#${markerId}-g)`}
                />
                <text
                  x={gArrowEnd.x + 5}
                  y={gArrowEnd.y + 11}
                  className="fill-[#7B287D] text-[10px] font-black"
                >
                  ∇g
                </text>
              </g>
            )}

            {/* Draggable point on g = 0 */}
            <circle
              cx={px}
              cy={py}
              r={metrics.isParallel ? 9 : 7}
              fill={metrics.isParallel ? '#10B981' : '#7B287D'}
              stroke="#330C2F"
              strokeWidth={2.5}
            />

            {/* Axis bounds */}
            <text x={pad} y={size - 12} className="fill-slate-500 text-[9px] font-mono">
              {xMin}
            </text>
            <text x={size - pad} y={size - 12} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
              x = {xMax}
            </text>
            <text x={pad - 6} y={size - pad} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
              {yMin}
            </text>
            <text x={pad - 6} y={pad + 8} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
              {yMax}
            </text>
          </svg>

          {/* Keyboard / mobile tap-fallback slider along constraint */}
          {curveSamples.length > 1 && (
            <div className="w-full max-w-[400px] mt-3 p-3 bg-slate-50 border-2 border-brand-dark/20 rounded-neo">
              <div className="flex justify-between text-[11px] font-bold text-slate-700 mb-1">
                <label htmlFor="constraint-slide">Slide point along g(x, y) = 0</label>
                <span className="font-mono text-[#7B287D]">
                  ({point.x.toFixed(2)}, {point.y.toFixed(2)})
                </span>
              </div>
              <input
                id="constraint-slide"
                type="range"
                min={0}
                max={curveSamples.length - 1}
                step={1}
                value={Math.min(curveSamples.length - 1, Math.max(0, sliderIdx))}
                onChange={(e) => handleSliderChange(parseInt(e.target.value, 10))}
                aria-label="Move point along constraint curve"
                className="w-full accent-[#7B287D]"
              />
            </div>
          )}
        </div>

        {/* Right Readout */}
        <div className="lg:col-span-5 space-y-3">
          <div className="p-3.5 bg-slate-50 border-2 border-brand-dark rounded-neo text-xs space-y-1.5 font-mono">
            <div>
              <span className="font-black text-emerald-700">Objective f(x, y) = </span>
              <span>{objExpr}</span>
            </div>
            <div>
              <span className="font-black text-brand-dark">Constraint g(x, y) = </span>
              <span>{conExpr} = 0</span>
            </div>
          </div>

          {/* Lagrange Parallelism Indicator */}
          <div
            className={cn(
              'p-4 border-3 border-brand-dark rounded-neo transition-colors',
              metrics.isParallel
                ? 'bg-emerald-100 shadow-[4px_4px_0px_0px_#330C2F]'
                : 'bg-white'
            )}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-black uppercase tracking-wider text-brand-dark">
                Lagrange Condition (∇f ∥ ∇g)
              </span>
              {metrics.isParallel ? (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 text-[10px] font-black uppercase bg-emerald-600 text-white rounded-neo">
                  <CheckCircle2 className="w-3 h-3" /> Parallel!
                </span>
              ) : (
                <span className="text-[10px] font-mono font-bold text-slate-500">
                  |cos θ| = {metrics.parallelism.toFixed(3)}
                </span>
              )}
            </div>

            <div className="mt-2 h-3 w-full bg-slate-200 border border-brand-dark rounded-sm overflow-hidden">
              <div
                style={{ width: `${Math.round(metrics.parallelism * 100)}%` }}
                className={cn(
                  'h-full transition-all duration-100',
                  metrics.isParallel ? 'bg-emerald-500' : 'bg-[#7B287D]'
                )}
              />
            </div>

            <div className="mt-2.5 text-xs text-slate-700">
              {metrics.isParallel ? (
                <span>
                  Contours of <strong>f</strong> are tangent to <strong>g = 0</strong> here, with{' '}
                  <span className="font-mono font-black text-emerald-800">
                    λ ≈ {metrics.lambda !== null ? metrics.lambda.toFixed(3) : '—'}
                  </span>
                  .
                </span>
              ) : (
                <span>
                  Drag the point along the black curve until the green (<strong>∇f</strong>) and
                  purple (<strong>∇g</strong>) arrows align.
                </span>
              )}
            </div>
          </div>

          {/* Live values */}
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="p-2.5 bg-white border-2 border-brand-dark/25 rounded-neo">
              <div className="text-[10px] font-bold uppercase text-slate-500">f(x, y)</div>
              <div className="font-mono font-black text-brand-dark text-sm">
                {metrics.fv !== null ? metrics.fv.toFixed(3) : '—'}
              </div>
            </div>
            <div className="p-2.5 bg-white border-2 border-brand-dark/25 rounded-neo">
              <div className="text-[10px] font-bold uppercase text-slate-500">g(x, y)</div>
              <div className="font-mono font-black text-slate-700 text-sm">
                {metrics.gv !== null ? metrics.gv.toFixed(4) : '—'}
              </div>
            </div>
            <div className="p-2.5 bg-emerald-50/70 border-2 border-emerald-700/30 rounded-neo">
              <div className="text-[10px] font-black uppercase text-emerald-800">∇f(x, y)</div>
              <div className="font-mono font-bold text-emerald-900">
                ({metrics.fx.toFixed(2)}, {metrics.fy.toFixed(2)})
              </div>
            </div>
            <div className="p-2.5 bg-[#F1D6FF]/40 border-2 border-[#7B287D]/30 rounded-neo">
              <div className="text-[10px] font-black uppercase text-[#7B287D]">∇g(x, y)</div>
              <div className="font-mono font-bold text-brand-dark">
                ({metrics.gx.toFixed(2)}, {metrics.gy.toFixed(2)})
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
