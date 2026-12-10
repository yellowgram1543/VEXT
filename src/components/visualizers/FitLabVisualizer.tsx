'use client';

import React, { useState, useMemo, useId } from 'react';
import { Activity, RotateCcw } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  computePolynomialMSE,
  evalPolynomial,
  fitPolynomialRidge,
  generateRegressionData,
} from '@/lib/classical-ml';

export interface FitLabData {
  trueFunction?: string;
  noise?: number;
  n?: number;
  seed?: number;
  degree?: {
    min?: number;
    max?: number;
    value?: number;
  };
  regularization?: {
    enabled?: boolean;
    type?: 'ridge';
    lambda?: number;
  };
  showErrorCurve?: boolean;
  instructions?: string;
}

export default function FitLabVisualizer({
  data,
  title,
  className,
}: {
  data?: FitLabData;
  title?: string;
  className?: string;
}) {
  const clipId = useId();
  const trueFunction = data?.trueFunction || 'sin(2*x)';
  const noise = data?.noise ?? 0.2;
  const n = data?.n ?? 20;
  const baseSeed = data?.seed ?? 7;
  const degMin = Math.max(1, Math.round(data?.degree?.min ?? 1));
  const degMax = Math.max(degMin, Math.min(16, Math.round(data?.degree?.max ?? 12)));
  const initDeg = Math.max(degMin, Math.min(degMax, Math.round(data?.degree?.value ?? 3)));
  const regEnabled = Boolean(data?.regularization?.enabled);
  const initLambda = data?.regularization?.lambda ?? 0;
  const showErrorCurve = data?.showErrorCurve !== false;

  const [degree, setDegree] = useState(initDeg);
  const [logLambda, setLogLambda] = useState<number>(
    initLambda > 0 ? Math.log10(initLambda) : -5
  );
  const [seedOffset, setSeedOffset] = useState(0);

  // Slider at -5 means exact lambda = 0 (unregularized)
  const lambda = regEnabled && logLambda > -4.95 ? Math.pow(10, logLambda) : 0;

  const dataset = useMemo(
    () =>
      generateRegressionData({
        trueFunction,
        noise,
        n,
        seed: baseSeed + seedOffset,
      }),
    [trueFunction, noise, n, baseSeed, seedOffset]
  );

  const currentFit = useMemo(
    () => fitPolynomialRidge(dataset.train, degree, lambda, dataset.xMin, dataset.xMax),
    [dataset, degree, lambda]
  );

  // Error U-curve across every degree in [degMin..degMax]
  const errorCurve = useMemo(() => {
    const out: Array<{ deg: number; trainMse: number; valMse: number }> = [];
    for (let d = degMin; d <= degMax; d += 1) {
      const fit = fitPolynomialRidge(dataset.train, d, lambda, dataset.xMin, dataset.xMax);
      out.push({
        deg: d,
        trainMse: computePolynomialMSE(fit, dataset.train),
        valMse: computePolynomialMSE(fit, dataset.val),
      });
    }
    return out;
  }, [dataset, degMin, degMax, lambda]);

  const currentErrors =
    errorCurve.find((e) => e.deg === degree) ?? {
      deg: degree,
      trainMse: computePolynomialMSE(currentFit, dataset.train),
      valMse: computePolynomialMSE(currentFit, dataset.val),
    };

  // Main plot bounds
  const { yMin, yMax } = useMemo(() => {
    const ys = [...dataset.train, ...dataset.val].map(([, y]) => y);
    const lo = Math.min(...ys, -1.5);
    const hi = Math.max(...ys, 1.5);
    const pad = Math.max(0.5, (hi - lo) * 0.25);
    return { yMin: lo - pad, yMax: hi + pad };
  }, [dataset]);

  const plotW = 460;
  const plotH = 260;
  const padL = 40;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const innerW = plotW - padL - padR;
  const innerH = plotH - padT - padB;
  const xSpan = dataset.xMax - dataset.xMin || 1;
  const ySpan = yMax - yMin || 1;

  const toX = (x: number) => padL + ((x - dataset.xMin) / xSpan) * innerW;
  const toY = (y: number) => padT + innerH - ((y - yMin) / ySpan) * innerH;

  const { truePath, fitPath } = useMemo(() => {
    const steps = 160;
    const tSegs: string[] = [];
    const fSegs: string[] = [];
    for (let i = 0; i <= steps; i += 1) {
      const x = dataset.xMin + (xSpan * i) / steps;
      const yt = dataset.evalTrue(x);
      const yf = evalPolynomial(currentFit, x);
      const px = toX(x).toFixed(1);
      tSegs.push(`${i === 0 ? 'M' : 'L'} ${px},${toY(yt).toFixed(1)}`);
      const clampedYf = Math.max(yMin - ySpan, Math.min(yMax + ySpan, yf));
      fSegs.push(`${i === 0 ? 'M' : 'L'} ${px},${toY(clampedYf).toFixed(1)}`);
    }
    return { truePath: tSegs.join(' '), fitPath: fSegs.join(' ') };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset, currentFit, yMin, yMax]);

  // U-curve chart (log-10 MSE so high-degree explosions remain readable!)
  const errW = 340;
  const errH = 195;
  const ePadL = 42;
  const ePadR = 14;
  const ePadT = 16;
  const ePadB = 30;
  const eInnerW = errW - ePadL - ePadR;
  const eInnerH = errH - ePadT - ePadB;

  const logVals = errorCurve.flatMap((e) => [
    Math.log10(Math.max(1e-4, e.trainMse)),
    Math.log10(Math.max(1e-4, Math.min(100, e.valMse))),
  ]);
  const eMinL = Math.min(...logVals, -2);
  const eMaxL = Math.max(...logVals, 0.5);
  const toErrX = (d: number) =>
    ePadL + ((d - degMin) / Math.max(1, degMax - degMin)) * eInnerW;
  const toErrY = (mse: number) => {
    const lv = Math.max(eMinL, Math.min(eMaxL, Math.log10(Math.max(1e-4, Math.min(100, mse)))));
    return ePadT + eInnerH - ((lv - eMinL) / (eMaxL - eMinL || 1)) * eInnerH;
  };

  const trainErrPath = errorCurve
    .map((e, i) => `${i === 0 ? 'M' : 'L'} ${toErrX(e.deg).toFixed(1)},${toErrY(e.trainMse).toFixed(1)}`)
    .join(' ');
  const valErrPath = errorCurve
    .map((e, i) => `${i === 0 ? 'M' : 'L'} ${toErrX(e.deg).toFixed(1)},${toErrY(e.valMse).toFixed(1)}`)
    .join(' ');

  const reset = () => {
    setDegree(initDeg);
    setLogLambda(initLambda > 0 ? Math.log10(initLambda) : -5);
    setSeedOffset(0);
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
          <Activity className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Bias–Variance & Regularization Lab'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setSeedOffset((s) => s + 1)}
            className="px-2.5 py-1 text-[10px] font-black uppercase border-2 border-brand-dark rounded-neo bg-white hover:bg-[#F1D6FF]"
          >
            New Sample
          </button>
          <button
            type="button"
            onClick={reset}
            aria-label="Reset fit lab"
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
        {/* Left: Polynomial Fit Plot + Sliders */}
        <div className="lg:col-span-7 space-y-4">
          <svg
            viewBox={`0 0 ${plotW} ${plotH}`}
            className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
            role="img"
            aria-label={`Degree ${degree} polynomial fit to ${trueFunction}`}
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={padL} y={padT} width={innerW} height={innerH} />
              </clipPath>
            </defs>

            <rect x={padL} y={padT} width={innerW} height={innerH} fill="#FAFAFC" stroke="#330C2F" strokeWidth={2} />

            <g clipPath={`url(#${clipId})`}>
              {/* True function */}
              <path d={truePath} fill="none" stroke="#330C2F" strokeWidth={2} strokeDasharray="5 4" opacity={0.65} />

              {/* Validation points */}
              {dataset.val.map(([x, y], i) => (
                <circle
                  key={`v-${i}`}
                  cx={toX(x)}
                  cy={toY(y)}
                  r={3.2}
                  fill="#0EA5E9"
                  fillOpacity={0.55}
                  stroke="#0369A1"
                  strokeWidth={1}
                />
              ))}

              {/* Train points */}
              {dataset.train.map(([x, y], i) => (
                <circle
                  key={`t-${i}`}
                  cx={toX(x)}
                  cy={toY(y)}
                  r={4.2}
                  fill="#7B287D"
                  stroke="#FFFFFF"
                  strokeWidth={1.3}
                />
              ))}

              {/* Fitted polynomial */}
              <path d={fitPath} fill="none" stroke="#7B287D" strokeWidth={3} strokeLinejoin="round" />
            </g>

            {/* Legend */}
            <g transform={`translate(${padL + 8}, ${padT + 14})`} className="text-[9px] font-bold">
              <circle cx={4} cy={-3} r={3.5} fill="#7B287D" />
              <text x={11} y={0} className="fill-brand-dark">Train ({dataset.train.length})</text>
              <circle cx={72} cy={-3} r={3.2} fill="#0EA5E9" />
              <text x={79} y={0} className="fill-sky-800">Val ({dataset.val.length})</text>
              <line x1={134} y1={-3} x2={150} y2={-3} stroke="#330C2F" strokeWidth={2} strokeDasharray="4 2" />
              <text x={154} y={0} className="fill-slate-600">True: {trueFunction}</text>
            </g>
          </svg>

          {/* Controls */}
          <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo space-y-3">
            <div>
              <div className="flex justify-between text-xs font-black mb-1">
                <span className="text-brand-dark">Polynomial Degree d</span>
                <span className="font-mono text-[#7B287D]">d = {degree}</span>
              </div>
              <input
                type="range"
                min={degMin}
                max={degMax}
                step={1}
                value={degree}
                onChange={(e) => setDegree(parseInt(e.target.value, 10))}
                aria-label="Polynomial degree"
                className="w-full accent-[#7B287D]"
              />
            </div>

            {regEnabled && (
              <div>
                <div className="flex justify-between text-xs font-black mb-1">
                  <span className="text-brand-dark">Ridge Penalty λ (log scale)</span>
                  <span className="font-mono text-[#7B287D]">
                    λ = {lambda === 0 ? '0 (off)' : lambda.toExponential(1)}
                  </span>
                </div>
                <input
                  type="range"
                  min={-5}
                  max={2}
                  step={0.1}
                  value={logLambda}
                  onChange={(e) => setLogLambda(parseFloat(e.target.value))}
                  aria-label="Ridge regularization lambda"
                  className="w-full accent-[#7B287D]"
                />
              </div>
            )}
          </div>
        </div>

        {/* Right: U-Curve Error Chart + Metrics */}
        <div className="lg:col-span-5 space-y-3.5">
          <div className="grid grid-cols-2 gap-2.5">
            <div className="p-3 bg-[#F1D6FF]/50 border-2 border-brand-dark rounded-neo">
              <div className="text-[10px] font-black uppercase text-[#7B287D]">Train MSE</div>
              <div className="font-mono font-black text-lg text-brand-dark">
                {currentErrors.trainMse.toFixed(4)}
              </div>
            </div>
            <div className="p-3 bg-sky-50 border-2 border-brand-dark rounded-neo">
              <div className="text-[10px] font-black uppercase text-sky-800">Val MSE</div>
              <div className="font-mono font-black text-lg text-sky-900">
                {currentErrors.valMse < 100
                  ? currentErrors.valMse.toFixed(4)
                  : currentErrors.valMse.toExponential(2)}
              </div>
            </div>
          </div>

          {showErrorCurve && (
            <div>
              <div className="text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1.5">
                Train vs Validation MSE (log₁₀ scale)
              </div>
              <svg
                viewBox={`0 0 ${errW} ${errH}`}
                className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo"
                role="img"
                aria-label="Training and validation error U-curve across polynomial degrees"
              >
                {/* Horizontal grid */}
                {[0, 0.5, 1].map((t) => {
                  const lv = eMinL + t * (eMaxL - eMinL);
                  const py = ePadT + eInnerH - t * eInnerH;
                  return (
                    <g key={t}>
                      <line x1={ePadL} y1={py} x2={errW - ePadR} y2={py} stroke="#E2E8F0" strokeWidth={1} />
                      <text x={ePadL - 5} y={py + 3} textAnchor="end" className="fill-slate-400 text-[8px] font-mono">
                        1e{lv.toFixed(0)}
                      </text>
                    </g>
                  );
                })}

                <line x1={ePadL} y1={ePadT + eInnerH} x2={errW - ePadR} y2={ePadT + eInnerH} stroke="#330C2F" strokeWidth={1.5} />
                <line x1={ePadL} y1={ePadT} x2={ePadL} y2={ePadT + eInnerH} stroke="#330C2F" strokeWidth={1.5} />

                {/* Current degree cursor */}
                <line
                  x1={toErrX(degree)}
                  y1={ePadT}
                  x2={toErrX(degree)}
                  y2={ePadT + eInnerH}
                  stroke="#330C2F"
                  strokeWidth={1.5}
                  strokeDasharray="3 3"
                />

                {/* Error curves */}
                <path d={trainErrPath} fill="none" stroke="#7B287D" strokeWidth={2.5} />
                <path d={valErrPath} fill="none" stroke="#0EA5E9" strokeWidth={2.5} />

                {/* Current dots */}
                <circle cx={toErrX(degree)} cy={toErrY(currentErrors.trainMse)} r={4.5} fill="#7B287D" stroke="#330C2F" strokeWidth={1.5} />
                <circle cx={toErrX(degree)} cy={toErrY(currentErrors.valMse)} r={4.5} fill="#0EA5E9" stroke="#330C2F" strokeWidth={1.5} />

                {/* X degree labels */}
                <text x={toErrX(degMin)} y={errH - 8} textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">
                  d={degMin}
                </text>
                <text x={toErrX(degMax)} y={errH - 8} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
                  d={degMax}
                </text>
              </svg>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
