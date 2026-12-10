'use client';

import React, { useState, useMemo, useEffect, useId } from 'react';
import { Play, Pause, StepForward, RotateCcw, Gauge, AlertTriangle } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  type OptimizerConfig,
  resolveSurface,
  runOptimizer,
} from '@/lib/optimizers';
import {
  computeLinearContourLevels,
  computeLogContourLevels,
  marchingSquares,
  sampleScalarGrid,
} from '@/lib/marching-squares';

export interface OptimizerRaceData {
  surface?: string;
  expr?: string;
  range?: {
    x: [number, number];
    y: [number, number];
  };
  start?: [number, number];
  optimizers?: OptimizerConfig[];
  steps?: number;
  editable?: Array<'lr' | 'beta' | 'sgdNoise'>;
  sgdNoise?: number;
  seed?: number;
  instructions?: string;
}

const DEFAULT_OPTIMIZERS: OptimizerConfig[] = [
  { type: 'gd', lr: 0.001, label: 'GD' },
  { type: 'momentum', lr: 0.001, beta: 0.9, label: 'Momentum' },
  { type: 'adam', lr: 0.05, label: 'Adam' },
];

export default function OptimizerRaceVisualizer({
  data,
  title,
  className,
}: {
  data?: OptimizerRaceData;
  title?: string;
  className?: string;
}) {
  const clipId = useId();
  const surface = useMemo(
    () => resolveSurface(data?.surface, data?.expr, data?.range),
    [data]
  );

  const initialStart: [number, number] = data?.start ?? [-1.5, 2];
  const totalSteps = Math.max(10, Math.min(2000, Math.round(data?.steps ?? 300)));
  const seed = data?.seed ?? 42;
  const editableSet = new Set(data?.editable ?? ['lr']);

  const baseOptimizers = useMemo(
    () => (data?.optimizers && data.optimizers.length > 0 ? data.optimizers : DEFAULT_OPTIMIZERS),
    [data]
  );

  const [lrs, setLrs] = useState<number[]>(() => baseOptimizers.map((o) => o.lr));
  const [sgdNoise, setSgdNoise] = useState<number>(data?.sgdNoise ?? 0);
  const [step, setStep] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(2);
  const [logLossScale, setLogLossScale] = useState<boolean>(surface.useLogContours);

  const trajectories = useMemo(() => {
    return baseOptimizers.map((opt, idx) =>
      runOptimizer({
        surface,
        start: initialStart,
        config: { ...opt, lr: lrs[idx] ?? opt.lr },
        steps: totalSteps,
        sgdNoise,
        seed,
        index: idx,
      })
    );
  }, [baseOptimizers, surface, initialStart, lrs, totalSteps, sgdNoise, seed]);

  // Animation loop
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((prev) => {
        if (prev >= totalSteps) {
          setPlaying(false);
          return totalSteps;
        }
        return Math.min(totalSteps, prev + speed);
      });
    }, 32);
    return () => window.clearInterval(id);
  }, [playing, speed, totalSteps]);

  // Contour plot dimensions
  const size = 380;
  const pad = 30;
  const inner = size - pad * 2;
  const [xMin, xMax] = surface.xRange;
  const [yMin, yMax] = surface.yRange;
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const toX = (x: number) => pad + ((x - xMin) / xSpan) * inner;
  const toY = (y: number) => size - pad - ((y - yMin) / ySpan) * inner;

  const contourPaths = useMemo(() => {
    const sampled = sampleScalarGrid(surface.f, xMin, xMax, yMin, yMax, 42);
    const levels = surface.useLogContours
      ? computeLogContourLevels(sampled.minV, sampled.maxV, 12)
      : computeLinearContourLevels(sampled.minV, sampled.maxV, 10);

    return levels
      .map((level, idx) => {
        const segs = marchingSquares(sampled.grid, level, xMin, xMax, yMin, yMax);
        if (segs.length === 0) return null;
        const d = segs
          .map(
            ([x1, y1, x2, y2]) =>
              `M ${toX(x1).toFixed(1)},${toY(y1).toFixed(1)} L ${toX(x2).toFixed(1)},${toY(y2).toFixed(1)}`
          )
          .join(' ');
        return { d, ratio: (idx + 1) / (levels.length + 1) };
      })
      .filter((c): c is { d: string; ratio: number } => c !== null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [surface, xMin, xMax, yMin, yMax]);

  // Loss vs Step chart bounds
  const lossChart = useMemo(() => {
    let minL = Infinity;
    let maxL = -Infinity;
    for (const tr of trajectories) {
      for (const pt of tr.points) {
        if (!Number.isFinite(pt.loss)) continue;
        const val = logLossScale ? Math.log10(Math.max(1e-6, pt.loss - Math.min(0, pt.loss) + 1e-6)) : pt.loss;
        if (Number.isFinite(val)) {
          if (val < minL) minL = val;
          if (val > maxL) maxL = val;
        }
      }
    }
    if (!Number.isFinite(minL) || !Number.isFinite(maxL) || maxL - minL < 1e-6) {
      minL = 0;
      maxL = 1;
    }
    // Cap extreme spikes in linear mode so early convergence stays readable
    const initLoss = trajectories[0]?.points[0]?.loss;
    if (!logLossScale && Number.isFinite(initLoss) && maxL > Math.abs(initLoss) * 4 + 1) {
      maxL = Math.abs(initLoss) * 4 + 1;
    }
    return { minL, maxL };
  }, [trajectories, logLossScale]);

  const lossW = 340;
  const lossH = 190;
  const lPadL = 40;
  const lPadR = 14;
  const lPadT = 16;
  const lPadB = 28;
  const lInnerW = lossW - lPadL - lPadR;
  const lInnerH = lossH - lPadT - lPadB;

  const toLossX = (s: number) => lPadL + (s / totalSteps) * lInnerW;
  const transformLoss = (loss: number) =>
    logLossScale ? Math.log10(Math.max(1e-6, Math.abs(loss) + 1e-6)) : loss;
  const toLossY = (loss: number) => {
    const v = transformLoss(loss);
    const clamped = Math.max(lossChart.minL, Math.min(lossChart.maxL, v));
    return lPadT + lInnerH - ((clamped - lossChart.minL) / (lossChart.maxL - lossChart.minL || 1)) * lInnerH;
  };

  const resetAll = () => {
    setPlaying(false);
    setStep(0);
    setLrs(baseOptimizers.map((o) => o.lr));
    setSgdNoise(data?.sgdNoise ?? 0);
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
          <Gauge className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : `Optimizer Race · ${surface.name}`}
          </span>
        </div>
        <span className="text-[11px] font-mono font-bold text-brand-dark/80">
          {surface.formulaLabel}
        </span>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      {/* Playback controls bar */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center gap-2.5">
        <button
          type="button"
          onClick={() => {
            if (step >= totalSteps) setStep(0);
            setPlaying((p) => !p);
          }}
          className="px-3.5 py-1.5 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo font-heading font-black text-xs uppercase tracking-wider flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F] hover:translate-x-[1px] hover:translate-y-[1px] hover:shadow-none transition-all"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {playing ? 'Pause' : step >= totalSteps ? 'Replay' : 'Play'}
        </button>

        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            setStep((s) => Math.min(totalSteps, s + 1));
          }}
          aria-label="Advance one optimizer step"
          className="px-2.5 py-1.5 bg-white text-brand-dark border-2 border-brand-dark rounded-neo text-xs font-black flex items-center gap-1 hover:bg-[#F1D6FF]"
        >
          <StepForward className="w-3.5 h-3.5" /> +1
        </button>

        <button
          type="button"
          onClick={resetAll}
          aria-label="Reset optimizer race"
          className="p-1.5 bg-white text-brand-dark border-2 border-brand-dark rounded-neo hover:bg-slate-100"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>

        <div className="flex-1 min-w-[140px] flex items-center gap-2">
          <input
            type="range"
            min={0}
            max={totalSteps}
            step={1}
            value={step}
            onChange={(e) => {
              setPlaying(false);
              setStep(parseInt(e.target.value, 10));
            }}
            aria-label="Optimizer step"
            className="w-full accent-[#7B287D]"
          />
          <span className="font-mono text-xs font-black text-brand-dark shrink-0 w-20 text-right">
            {step}/{totalSteps}
          </span>
        </div>

        <div className="flex border-2 border-brand-dark rounded-neo overflow-hidden bg-white">
          {[1, 3, 8].map((sp) => (
            <button
              key={sp}
              type="button"
              onClick={() => setSpeed(sp)}
              className={cn(
                'px-2 py-1 text-[10px] font-black',
                speed === sp ? 'bg-brand-dark text-white' : 'text-brand-dark'
              )}
            >
              {sp}×
            </button>
          ))}
        </div>
      </div>

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left: Contour Plot with Trajectories */}
        <div className="lg:col-span-6 flex flex-col items-center">
          <svg
            viewBox={`0 0 ${size} ${size}`}
            className="w-full max-w-[390px] h-auto bg-white border-2 border-brand-dark rounded-neo"
            role="img"
            aria-label={`Optimizer trajectories on ${surface.name} surface`}
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={pad} y={pad} width={inner} height={inner} />
              </clipPath>
            </defs>

            <rect
              x={pad}
              y={pad}
              width={inner}
              height={inner}
              fill="#FAFAFC"
              stroke="#330C2F"
              strokeWidth={2}
            />

            <g clipPath={`url(#${clipId})`}>
              {/* Contours */}
              {contourPaths.map((c, idx) => (
                <path
                  key={idx}
                  d={c.d}
                  fill="none"
                  stroke="#CBD5E1"
                  strokeWidth={1.3}
                  opacity={0.6 + c.ratio * 0.4}
                />
              ))}

              {/* Known minima */}
              {surface.minima.map(([mx, my], idx) => (
                <g key={idx} transform={`translate(${toX(mx)}, ${toY(my)})`}>
                  <circle r={6} fill="#10B981" fillOpacity={0.25} stroke="#10B981" strokeWidth={1.5} />
                  <line x1={-4} y1={-4} x2={4} y2={4} stroke="#065F46" strokeWidth={1.8} />
                  <line x1={-4} y1={4} x2={4} y2={-4} stroke="#065F46" strokeWidth={1.8} />
                </g>
              ))}

              {/* Start point */}
              <circle
                cx={toX(initialStart[0])}
                cy={toY(initialStart[1])}
                r={5}
                fill="#FFFFFF"
                stroke="#330C2F"
                strokeWidth={2.5}
              />

              {/* Optimizer paths up to current step */}
              {trajectories.map((tr, idx) => {
                const visible = tr.points.slice(0, Math.min(step + 1, tr.points.length));
                if (visible.length === 0) return null;
                const d = visible
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.x).toFixed(1)},${toY(pt.y).toFixed(1)}`)
                  .join(' ');
                const head = visible[visible.length - 1];
                return (
                  <g key={idx}>
                    {visible.length > 1 && (
                      <path
                        d={d}
                        fill="none"
                        stroke={tr.color}
                        strokeWidth={2.5}
                        strokeLinejoin="round"
                        strokeLinecap="round"
                        opacity={0.9}
                      />
                    )}
                    <circle
                      cx={toX(head.x)}
                      cy={toY(head.y)}
                      r={5.5}
                      fill={tr.color}
                      stroke="#330C2F"
                      strokeWidth={2}
                    />
                  </g>
                );
              })}
            </g>

            {/* Axis bounds */}
            <text x={pad} y={size - 10} className="fill-slate-500 text-[9px] font-mono">
              {xMin}
            </text>
            <text x={size - pad} y={size - 10} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
              x = {xMax}
            </text>
            <text x={pad - 5} y={size - pad} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
              {yMin}
            </text>
            <text x={pad - 5} y={pad + 8} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
              {yMax}
            </text>
          </svg>
        </div>

        {/* Right: Loss vs Step + Optimizer Sliders */}
        <div className="lg:col-span-6 space-y-4">
          {/* Loss vs Step chart */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10px] font-black uppercase tracking-wider text-slate-600">
                Loss vs Step
              </span>
              <button
                type="button"
                onClick={() => setLogLossScale((v) => !v)}
                className="px-2 py-0.5 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo bg-white hover:bg-[#F1D6FF]"
              >
                {logLossScale ? 'Log₁₀ scale' : 'Linear scale'}
              </button>
            </div>

            <svg
              viewBox={`0 0 ${lossW} ${lossH}`}
              className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
              role="img"
              aria-label="Loss versus step chart"
            >
              {/* Grid */}
              {[0, 0.5, 1].map((t) => {
                const v = lossChart.minL + t * (lossChart.maxL - lossChart.minL);
                const py = lPadT + lInnerH - t * lInnerH;
                return (
                  <g key={t}>
                    <line x1={lPadL} y1={py} x2={lossW - lPadR} y2={py} stroke="#E2E8F0" strokeWidth={1} />
                    <text x={lPadL - 5} y={py + 3} textAnchor="end" className="fill-slate-400 text-[8px] font-mono">
                      {logLossScale ? `1e${v.toFixed(0)}` : v.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              <line x1={lPadL} y1={lPadT + lInnerH} x2={lossW - lPadR} y2={lPadT + lInnerH} stroke="#330C2F" strokeWidth={1.5} />
              <line x1={lPadL} y1={lPadT} x2={lPadL} y2={lPadT + lInnerH} stroke="#330C2F" strokeWidth={1.5} />

              {/* Full faint curves + active solid curves */}
              {trajectories.map((tr, idx) => {
                const stride = Math.max(1, Math.floor(tr.points.length / 200));
                const fullPts = tr.points.filter((_, i) => i % stride === 0 || i === tr.points.length - 1);
                const fullD = fullPts
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toLossX(pt.step).toFixed(1)},${toLossY(pt.loss).toFixed(1)}`)
                  .join(' ');
                const activePts = fullPts.filter((pt) => pt.step <= step);
                const activeD = activePts
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toLossX(pt.step).toFixed(1)},${toLossY(pt.loss).toFixed(1)}`)
                  .join(' ');
                return (
                  <g key={idx}>
                    {fullPts.length > 1 && (
                      <path d={fullD} fill="none" stroke={tr.color} strokeWidth={1.2} opacity={0.25} />
                    )}
                    {activePts.length > 1 && (
                      <path d={activeD} fill="none" stroke={tr.color} strokeWidth={2.5} />
                    )}
                  </g>
                );
              })}

              {/* Step cursor */}
              <line
                x1={toLossX(step)}
                y1={lPadT}
                x2={toLossX(step)}
                y2={lPadT + lInnerH}
                stroke="#330C2F"
                strokeWidth={1.5}
                strokeDasharray="3 3"
              />
            </svg>
          </div>

          {/* Per-optimizer live readout + lr sliders */}
          <div className="space-y-2.5">
            {trajectories.map((tr, idx) => {
              const ptIdx = Math.min(step, tr.points.length - 1);
              const pt = tr.points[ptIdx];
              const isDivergedNow = tr.diverged && step >= tr.points.length;
              const logLr = Math.log10(Math.max(1e-5, lrs[idx] ?? tr.lr));

              return (
                <div
                  key={idx}
                  className="p-3 bg-slate-50 border-2 border-brand-dark rounded-neo space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className="w-3 h-3 rounded-full border-2 border-brand-dark shrink-0"
                        style={{ backgroundColor: tr.color }}
                      />
                      <span className="font-heading font-black text-xs uppercase text-brand-dark">
                        {tr.label}
                      </span>
                      {isDivergedNow && (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 text-[9px] font-black uppercase bg-red-600 text-white rounded">
                          <AlertTriangle className="w-2.5 h-2.5" /> Diverged
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-xs font-bold text-slate-700">
                      loss: {pt && Number.isFinite(pt.loss) ? pt.loss.toExponential(2) : '—'}
                    </span>
                  </div>

                  {editableSet.has('lr') && (
                    <div className="flex items-center gap-2">
                      <label
                        htmlFor={`opt-lr-${idx}`}
                        className="text-[10px] font-black uppercase text-slate-500 w-7"
                      >
                        lr
                      </label>
                      <input
                        id={`opt-lr-${idx}`}
                        type="range"
                        min={-4.5}
                        max={-0.3}
                        step={0.05}
                        value={Math.max(-4.5, Math.min(-0.3, logLr))}
                        onChange={(e) => {
                          const nextLr = Number(Math.pow(10, parseFloat(e.target.value)).toPrecision(2));
                          setLrs((prev) => prev.map((v, i) => (i === idx ? nextLr : v)));
                        }}
                        aria-label={`Learning rate for ${tr.label}`}
                        className="flex-1 accent-[#7B287D]"
                      />
                      <span className="font-mono text-[11px] font-bold text-brand-dark w-16 text-right">
                        {(lrs[idx] ?? tr.lr).toPrecision(2)}
                      </span>
                    </div>
                  )}
                </div>
              );
            })}

            {/* Optional SGD Noise slider */}
            {(data?.sgdNoise !== undefined || editableSet.has('sgdNoise')) && (
              <div className="p-3 bg-[#F1D6FF]/40 border-2 border-brand-dark rounded-neo">
                <div className="flex justify-between text-xs font-bold mb-1">
                  <label htmlFor="opt-sgd-noise">SGD Gradient Noise σ</label>
                  <span className="font-mono text-[#7B287D]">{sgdNoise.toFixed(2)}</span>
                </div>
                <input
                  id="opt-sgd-noise"
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={sgdNoise}
                  onChange={(e) => setSgdNoise(parseFloat(e.target.value))}
                  aria-label="SGD gradient noise standard deviation"
                  className="w-full accent-[#7B287D]"
                />
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
