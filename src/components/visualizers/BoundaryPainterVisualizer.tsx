'use client';

import React, { useState, useMemo, useRef, useEffect } from 'react';
import { Layers, RotateCcw, Sparkles } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  type ClassifierKind,
  type Dataset2DKind,
  type LabeledPoint2D,
  generate2DDataset,
  trainClassifier,
} from '@/lib/classical-ml';

export interface BoundaryPainterData {
  dataset?: Dataset2DKind;
  points?: Array<[number, number, number]>;
  seed?: number;
  models?: ClassifierKind[];
  params?: {
    knn?: { k?: number };
    'svm-rbf'?: { C?: number; gamma?: number };
    tree?: { maxDepth?: number };
  };
  allowDrawing?: boolean;
  instructions?: string;
}

const MODEL_LABELS: Record<ClassifierKind, string> = {
  logistic: 'Logistic',
  knn: 'k-NN',
  'svm-rbf': 'RBF SVM',
  tree: 'CART Tree',
};

const WORLD_MIN = -2.6;
const WORLD_MAX = 2.6;

export default function BoundaryPainterVisualizer({
  data,
  title,
  className,
}: {
  data?: BoundaryPainterData;
  title?: string;
  className?: string;
}) {
  const datasetKind: Dataset2DKind = data?.dataset ?? 'moons';
  const seed = data?.seed ?? 1;
  const allowDrawing = data?.allowDrawing !== false;

  const availableModels = useMemo<ClassifierKind[]>(
    () =>
      data?.models && data.models.length > 0
        ? data.models
        : ['logistic', 'knn', 'svm-rbf', 'tree'],
    [data]
  );

  const initialPoints = useMemo<LabeledPoint2D[]>(() => {
    if (datasetKind === 'custom' && data?.points && data.points.length > 0) {
      return data.points.map(([x, y, lbl]) => ({
        x,
        y,
        label: lbl ? 1 : 0,
      }));
    }
    const genKind = datasetKind === 'custom' ? 'moons' : datasetKind;
    return generate2DDataset(genKind, 120, seed);
  }, [datasetKind, data, seed]);

  const [points, setPoints] = useState<LabeledPoint2D[]>(() => initialPoints);
  const [model, setModel] = useState<ClassifierKind>(() => availableModels[0] ?? 'logistic');
  const [drawClass, setDrawClass] = useState<0 | 1>(0);
  const [kVal, setKVal] = useState<number>(data?.params?.knn?.k ?? 5);
  const [cVal, setCVal] = useState<number>(data?.params?.['svm-rbf']?.C ?? 1);
  const [gammaVal, setGammaVal] = useState<number>(data?.params?.['svm-rbf']?.gamma ?? 1);
  const [maxDepth, setMaxDepth] = useState<number>(data?.params?.tree?.maxDepth ?? 3);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const trained = useMemo(
    () =>
      trainClassifier(model, points, {
        k: kVal,
        C: cVal,
        gamma: gammaVal,
        maxDepth,
      }),
    [model, points, kVal, cVal, gammaVal, maxDepth]
  );

  // Paint decision region background on canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const res = 54;
    if (canvas.width !== res || canvas.height !== res) {
      canvas.width = res;
      canvas.height = res;
    }

    const img = ctx.createImageData(res, res);
    const span = WORLD_MAX - WORLD_MIN;

    for (let row = 0; row < res; row += 1) {
      const y = WORLD_MAX - ((row + 0.5) / res) * span;
      for (let col = 0; col < res; col += 1) {
        const x = WORLD_MIN + ((col + 0.5) / res) * span;
        const p1 = trained.predictProb(x, y);
        const idx = (row * res + col) * 4;

        // Blend Class 0 (#A7C7E7 -> rgb(167,199,231)) to Class 1 (#7B287D -> rgb(123,40,125))
        // Highlight near p=0.5 decision boundary cleanly in pale lavender
        const conf = Math.abs(p1 - 0.5) * 2; // 0 at boundary, 1 far
        const nearBoundary = conf < 0.08;
        if (nearBoundary) {
          img.data[idx] = 51;
          img.data[idx + 1] = 12;
          img.data[idx + 2] = 47;
          img.data[idx + 3] = 160;
        } else if (p1 >= 0.5) {
          img.data[idx] = 123;
          img.data[idx + 1] = 40;
          img.data[idx + 2] = 125;
          img.data[idx + 3] = Math.round(45 + conf * 115);
        } else {
          img.data[idx] = 14;
          img.data[idx + 1] = 165;
          img.data[idx + 2] = 233;
          img.data[idx + 3] = Math.round(45 + conf * 105);
        }
      }
    }

    ctx.putImageData(img, 0, 0);
  }, [trained]);

  const size = 340;
  const toPx = (x: number) => ((x - WORLD_MIN) / (WORLD_MAX - WORLD_MIN)) * size;
  const toPy = (y: number) => ((WORLD_MAX - y) / (WORLD_MAX - WORLD_MIN)) * size;

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!allowDrawing) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) / rect.width) * size;
    const sy = ((e.clientY - rect.top) / rect.height) * size;
    const wx = WORLD_MIN + (sx / size) * (WORLD_MAX - WORLD_MIN);
    const wy = WORLD_MAX - (sy / size) * (WORLD_MAX - WORLD_MIN);
    const label: 0 | 1 = e.shiftKey ? 1 : drawClass;
    setPoints((prev) => [...prev, { x: wx, y: wy, label }]);
  };

  const reset = () => {
    setPoints(initialPoints);
    setKVal(data?.params?.knn?.k ?? 5);
    setCVal(data?.params?.['svm-rbf']?.C ?? 1);
    setGammaVal(data?.params?.['svm-rbf']?.gamma ?? 1);
    setMaxDepth(data?.params?.tree?.maxDepth ?? 3);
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
          <Layers className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Decision Boundary Painter'}
          </span>
        </div>
        <button
          type="button"
          onClick={reset}
          aria-label="Reset boundary painter"
          className="p-1.5 bg-white border-2 border-brand-dark rounded-neo hover:bg-slate-100"
        >
          <RotateCcw className="w-3.5 h-3.5 text-brand-dark" />
        </button>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      {/* Model Switcher Tabs */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {availableModels.map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setModel(m)}
              className={cn(
                'px-3 py-1.5 text-xs font-heading font-black uppercase border-2 border-brand-dark rounded-neo transition-all',
                model === m
                  ? 'bg-[#7B287D] text-white shadow-[3px_3px_0px_0px_#330C2F]'
                  : 'bg-white text-brand-dark hover:bg-[#F1D6FF]'
              )}
            >
              {MODEL_LABELS[m]}
            </button>
          ))}
        </div>

        <div className="px-3 py-1 bg-white border-2 border-brand-dark rounded-neo text-xs font-black flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-[#7B287D]" />
          Train Acc:{' '}
          <span className="font-mono text-[#7B287D]">
            {(trained.trainAccuracy * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Interactive Canvas + SVG Overlay */}
        <div className="lg:col-span-7 flex flex-col items-center">
          <div className="relative w-full max-w-[360px] aspect-square border-3 border-brand-dark rounded-neo overflow-hidden bg-white">
            <canvas
              ref={canvasRef}
              className="absolute inset-0 w-full h-full"
              style={{ imageRendering: 'auto' }}
            />
            <svg
              viewBox={`0 0 ${size} ${size}`}
              className={cn(
                'relative z-10 w-full h-full select-none',
                allowDrawing ? 'cursor-crosshair' : ''
              )}
              role="img"
              aria-label={`${MODEL_LABELS[model]} decision boundary on ${datasetKind}`}
              onClick={handleSvgClick}
            >
              {/* Subtle axes */}
              <line x1={0} y1={size / 2} x2={size} y2={size / 2} stroke="#330C2F" strokeOpacity={0.2} strokeDasharray="3 3" />
              <line x1={size / 2} y1={0} x2={size / 2} y2={size} stroke="#330C2F" strokeOpacity={0.2} strokeDasharray="3 3" />

              {points.map((pt, idx) => {
                const px = toPx(pt.x);
                const py = toPy(pt.y);
                return pt.label === 0 ? (
                  <circle
                    key={idx}
                    cx={px}
                    cy={py}
                    r={4.8}
                    fill="#0EA5E9"
                    stroke="#330C2F"
                    strokeWidth={1.6}
                  />
                ) : (
                  <rect
                    key={idx}
                    x={px - 4.4}
                    y={py - 4.4}
                    width={8.8}
                    height={8.8}
                    transform={`rotate(45 ${px} ${py})`}
                    fill="#7B287D"
                    stroke="#FFFFFF"
                    strokeWidth={1.4}
                  />
                );
              })}
            </svg>
          </div>
        </div>

        {/* Right Controls */}
        <div className="lg:col-span-5 space-y-4">
          {allowDrawing && (
            <div className="p-4 bg-slate-50 border-2 border-brand-dark rounded-neo space-y-2.5">
              <div className="text-[10px] font-black uppercase tracking-wider text-slate-600">
                Click Canvas to Add Points
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setDrawClass(0)}
                  className={cn(
                    'px-3 py-2 text-xs font-black border-2 border-brand-dark rounded-neo flex items-center justify-center gap-1.5',
                    drawClass === 0 ? 'bg-sky-500 text-white' : 'bg-white text-brand-dark'
                  )}
                >
                  ● Class A
                </button>
                <button
                  type="button"
                  onClick={() => setDrawClass(1)}
                  className={cn(
                    'px-3 py-2 text-xs font-black border-2 border-brand-dark rounded-neo flex items-center justify-center gap-1.5',
                    drawClass === 1 ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark'
                  )}
                >
                  ◆ Class B
                </button>
              </div>
              <p className="text-[10px] text-slate-500">
                Tip: Shift+Click always drops a Class B point. ({points.length} total points)
              </p>
            </div>
          )}

          {/* Hyperparameter Sliders */}
          <div className="p-4 bg-white border-2 border-brand-dark rounded-neo space-y-3">
            <div className="text-[10px] font-black uppercase tracking-wider text-slate-600">
              {MODEL_LABELS[model]} Hyperparameters
            </div>

            {model === 'logistic' && (
              <p className="text-xs text-slate-600 leading-relaxed">
                Linear decision boundary <strong>w · x + b = 0</strong>. Try it on{' '}
                <strong>moons</strong> or <strong>circles</strong> to see where linear models fail!
              </p>
            )}

            {model === 'knn' && (
              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <span>Neighbors k</span>
                  <span className="font-mono text-[#7B287D]">k = {kVal}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={25}
                  step={2}
                  value={kVal}
                  onChange={(e) => setKVal(parseInt(e.target.value, 10))}
                  aria-label="k-NN neighbors k"
                  className="w-full accent-[#7B287D]"
                />
              </div>
            )}

            {model === 'svm-rbf' && (
              <>
                <div>
                  <div className="flex justify-between text-xs font-bold mb-1">
                    <span>Regularization C</span>
                    <span className="font-mono text-[#7B287D]">{cVal.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={-1}
                    max={1.5}
                    step={0.1}
                    value={Math.log10(Math.max(0.1, cVal))}
                    onChange={(e) => setCVal(Number(Math.pow(10, parseFloat(e.target.value)).toPrecision(2)))}
                    aria-label="SVM regularization C"
                    className="w-full accent-[#7B287D]"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs font-bold mb-1">
                    <span>RBF Kernel γ</span>
                    <span className="font-mono text-[#7B287D]">{gammaVal.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={-1}
                    max={1}
                    step={0.1}
                    value={Math.log10(Math.max(0.1, gammaVal))}
                    onChange={(e) =>
                      setGammaVal(Number(Math.pow(10, parseFloat(e.target.value)).toPrecision(2)))
                    }
                    aria-label="SVM RBF kernel gamma"
                    className="w-full accent-[#7B287D]"
                  />
                </div>
              </>
            )}

            {model === 'tree' && (
              <div>
                <div className="flex justify-between text-xs font-bold mb-1">
                  <span>Max Depth</span>
                  <span className="font-mono text-[#7B287D]">depth = {maxDepth}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={7}
                  step={1}
                  value={maxDepth}
                  onChange={(e) => setMaxDepth(parseInt(e.target.value, 10))}
                  aria-label="Decision tree max depth"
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
