'use client';

import React, { useState, useMemo, useEffect } from 'react';
import { Grid3X3, Play, Pause, StepForward, RotateCcw } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  CONV_PRESETS,
  type ConvPresetName,
  computeConv2D,
} from '@/lib/deep-learning';

export interface ConvStepperData {
  input?: number[][];
  image?: string;
  kernel?: number[][];
  stride?: number;
  padding?: number;
  editable?: Array<'kernel' | 'stride' | 'padding'>;
  presets?: ConvPresetName[];
  instructions?: string;
}

const DEFAULT_INPUT: number[][] = [
  [0, 0, 0, 0, 0],
  [0, 1, 1, 1, 0],
  [0, 1, 0, 1, 0],
  [0, 1, 1, 1, 0],
  [0, 0, 0, 0, 0],
];

const DEFAULT_KERNEL: number[][] = [
  [1, 0, -1],
  [1, 0, -1],
  [1, 0, -1],
];

export default function ConvStepperVisualizer({
  data,
  title,
  className,
}: {
  data?: ConvStepperData;
  title?: string;
  className?: string;
}) {
  const baseInput = useMemo(
    () => (data?.input && data.input.length > 0 ? data.input : DEFAULT_INPUT),
    [data]
  );
  const initKernel = useMemo(
    () => (data?.kernel && data.kernel.length > 0 ? data.kernel : DEFAULT_KERNEL),
    [data]
  );
  const initStride = Math.max(1, Math.min(3, Math.round(data?.stride ?? 1)));
  const initPadding = Math.max(0, Math.min(2, Math.round(data?.padding ?? 0)));
  const editableSet = new Set(data?.editable ?? ['kernel', 'stride', 'padding']);
  const presets: ConvPresetName[] =
    data?.presets && data.presets.length > 0
      ? data.presets
      : ['edge-vertical', 'edge-horizontal', 'blur', 'sharpen'];

  const [imageMatrix, setImageMatrix] = useState<number[][] | null>(null);
  const [kernel, setKernel] = useState<number[][]>(() => initKernel.map((r) => [...r]));
  const [stride, setStride] = useState<number>(initStride);
  const [padding, setPadding] = useState<number>(initPadding);
  const [stepIdx, setStepIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);

  // Optional grayscale image sampling to 6x6 matrix when `image` is given instead of `input`
  useEffect(() => {
    if (!data?.image || data?.input) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const dim = 6;
      const canvas = document.createElement('canvas');
      canvas.width = dim;
      canvas.height = dim;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, dim, dim);
      const px = ctx.getImageData(0, 0, dim, dim).data;
      const mat: number[][] = [];
      for (let r = 0; r < dim; r += 1) {
        const row: number[] = [];
        for (let c = 0; c < dim; c += 1) {
          const off = (r * dim + c) * 4;
          const gray = (0.299 * px[off] + 0.587 * px[off + 1] + 0.114 * px[off + 2]) / 255;
          row.push(Number(gray.toFixed(2)));
        }
        mat.push(row);
      }
      setImageMatrix(mat);
    };
    img.src = data.image;
    return () => {
      cancelled = true;
    };
  }, [data?.image, data?.input]);

  const input = imageMatrix ?? baseInput;

  const conv = useMemo(
    () => computeConv2D(input, kernel, stride, padding),
    [input, kernel, stride, padding]
  );

  const totalSteps = conv.steps.length;
  const safeIdx = Math.min(stepIdx, Math.max(0, totalSteps - 1));
  const currentStep = conv.steps[safeIdx] ?? null;

  useEffect(() => {
    if (!playing || totalSteps === 0) return;
    const timer = window.setTimeout(() => {
      setStepIdx((idx) => {
        const next = idx + 1;
        if (next >= totalSteps) {
          setPlaying(false);
          return totalSteps - 1;
        }
        return next;
      });
    }, 600);
    return () => window.clearTimeout(timer);
  }, [playing, safeIdx, totalSteps]);

  const reset = () => {
    setPlaying(false);
    setKernel(initKernel.map((r) => [...r]));
    setStride(initStride);
    setPadding(initPadding);
    setStepIdx(0);
  };

  const kSize = kernel.length;
  const nSize = input.length;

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
          <Grid3X3 className="w-4 h-4 text-brand-dark shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : '2D Convolution Stepper'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              if (safeIdx >= totalSteps - 1) setStepIdx(0);
              setPlaying((p) => !p);
            }}
            className="px-3 py-1 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo text-[10px] font-black uppercase flex items-center gap-1"
          >
            {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            {playing ? 'Pause' : 'Slide'}
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setStepIdx((i) => (totalSteps > 0 ? (i + 1) % totalSteps : 0));
            }}
            aria-label="Next convolution position"
            className="px-2 py-1 bg-white text-brand-dark border-2 border-brand-dark rounded-neo text-[10px] font-black flex items-center gap-1"
          >
            <StepForward className="w-3 h-3" /> Step
          </button>
          <button
            type="button"
            onClick={reset}
            aria-label="Reset convolution stepper"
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

      {/* Output-size formula + stride/padding + presets */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="font-mono font-bold text-brand-dark bg-white px-3 py-1.5 border-2 border-brand-dark rounded-neo">
          out = ⌊(n + 2p − k) / s⌋ + 1 = ⌊({nSize} + 2·{padding} − {kSize}) / {stride}⌋ + 1 ={' '}
          <span className="text-[#7B287D] font-black">{conv.outRows}</span>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {editableSet.has('stride') && (
            <div className="flex items-center gap-1">
              <span className="font-black text-[10px] uppercase text-slate-500">Stride:</span>
              {[1, 2].map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => {
                    setStride(s);
                    setStepIdx(0);
                  }}
                  className={cn(
                    'w-6 h-6 border-2 border-brand-dark rounded font-mono font-black text-xs',
                    stride === s ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark'
                  )}
                >
                  {s}
                </button>
              ))}
            </div>
          )}

          {editableSet.has('padding') && (
            <div className="flex items-center gap-1">
              <span className="font-black text-[10px] uppercase text-slate-500">Pad:</span>
              {[0, 1].map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => {
                    setPadding(p);
                    setStepIdx(0);
                  }}
                  className={cn(
                    'w-6 h-6 border-2 border-brand-dark rounded font-mono font-black text-xs',
                    padding === p ? 'bg-[#7B287D] text-white' : 'bg-white text-brand-dark'
                  )}
                >
                  {p}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Presets bar */}
      {editableSet.has('kernel') && (
        <div className="px-5 py-2 bg-white border-b border-brand-dark/15 flex flex-wrap items-center gap-2">
          <span className="text-[10px] font-black uppercase text-slate-500">Kernel Presets:</span>
          {presets.map((pKey) => {
            const preset = CONV_PRESETS[pKey];
            if (!preset) return null;
            return (
              <button
                key={pKey}
                type="button"
                onClick={() => {
                  setKernel(preset.kernel.map((r) => [...r]));
                  setStepIdx(0);
                }}
                className="px-2.5 py-0.5 text-[10px] font-black border-2 border-brand-dark rounded-neo bg-slate-50 hover:bg-[#F1D6FF] text-brand-dark"
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      )}

      {/* Main 3-panel convolution visual: Input -> Kernel -> Output */}
      <div className="p-5 grid grid-cols-1 md:grid-cols-3 gap-5 items-start">
        {/* Input Grid (with padding) */}
        <div className="flex flex-col items-center gap-2">
          <span className="text-[10px] font-black uppercase tracking-wider text-slate-600">
            Input ({conv.padded.length}×{conv.padded[0]?.length ?? 0}
            {padding > 0 ? `, pad=${padding}` : ''})
          </span>
          <div
            className="grid gap-1 p-2 bg-slate-50 border-2 border-brand-dark rounded-neo"
            style={{ gridTemplateColumns: `repeat(${conv.padded[0]?.length ?? 1}, minmax(0, 1fr))` }}
          >
            {conv.padded.map((row, r) =>
              row.map((val, c) => {
                const isPad =
                  r < padding ||
                  c < padding ||
                  r >= padding + input.length ||
                  c >= padding + (input[0]?.length ?? 0);
                const inWindow =
                  currentStep !== null &&
                  r >= currentStep.inR0 &&
                  r < currentStep.inR0 + kernel.length &&
                  c >= currentStep.inC0 &&
                  c < currentStep.inC0 + (kernel[0]?.length ?? 0);
                return (
                  <div
                    key={`in-${r}-${c}`}
                    className={cn(
                      'w-9 h-9 flex items-center justify-center font-mono text-xs font-black rounded border transition-colors',
                      inWindow
                        ? 'bg-[#7B287D] text-white border-brand-dark ring-2 ring-amber-400'
                        : isPad
                          ? 'bg-slate-200/70 text-slate-400 border-dashed border-slate-400'
                          : val > 0
                            ? 'bg-[#A7C7E7]/60 text-brand-dark border-brand-dark/30'
                            : 'bg-white text-slate-500 border-brand-dark/20'
                    )}
                  >
                    {Number.isInteger(val) ? val : val.toFixed(1)}
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Kernel Grid + Element-wise Products */}
        <div className="flex flex-col items-center gap-3">
          <span className="text-[10px] font-black uppercase tracking-wider text-slate-600">
            Kernel ({kernel.length}×{kernel[0]?.length ?? 0})
          </span>
          <div
            className="grid gap-1 p-2 bg-[#F1D6FF]/50 border-2 border-brand-dark rounded-neo"
            style={{ gridTemplateColumns: `repeat(${kernel[0]?.length ?? 1}, minmax(0, 1fr))` }}
          >
            {kernel.map((row, r) =>
              row.map((val, c) =>
                editableSet.has('kernel') ? (
                  <input
                    key={`k-${r}-${c}`}
                    type="number"
                    step={0.5}
                    value={val}
                    onChange={(e) => {
                      const num = parseFloat(e.target.value);
                      if (!Number.isFinite(num)) return;
                      setKernel((prev) =>
                        prev.map((kr, ri) =>
                          ri === r ? kr.map((kv, ci) => (ci === c ? num : kv)) : kr
                        )
                      );
                    }}
                    aria-label={`Kernel weight row ${r + 1} col ${c + 1}`}
                    className="w-11 h-9 text-center font-mono text-xs font-black bg-white border-2 border-brand-dark rounded"
                  />
                ) : (
                  <div
                    key={`k-${r}-${c}`}
                    className="w-10 h-9 flex items-center justify-center font-mono text-xs font-black bg-white border border-brand-dark rounded"
                  >
                    {val}
                  </div>
                )
              )
            )}
          </div>

          {/* Element-wise dot product */}
          {currentStep && (
            <div className="w-full p-3 bg-slate-50 border-2 border-brand-dark rounded-neo text-center space-y-1.5">
              <div className="text-[10px] font-black uppercase text-slate-600">
                Patch × Kernel at ({currentStep.outR}, {currentStep.outC})
              </div>
              <div className="font-mono text-[11px] text-slate-700 leading-relaxed">
                {currentStep.products.flatMap((r, ri) =>
                  r.map((p, ci) => (
                    <span key={`${ri}-${ci}`} className="inline-block mx-1">
                      ({currentStep.patch[ri][ci]}×{kernel[ri][ci]}=
                      <strong className="text-[#7B287D]">
                        {Number.isInteger(p) ? p : p.toFixed(2)}
                      </strong>
                      )
                    </span>
                  ))
                )}
              </div>
              <div className="pt-1 border-t border-brand-dark/15 font-mono text-sm font-black text-[#7B287D]">
                Sum = {Number.isInteger(currentStep.sum) ? currentStep.sum : currentStep.sum.toFixed(2)}
              </div>
            </div>
          )}
        </div>

        {/* Output Feature Map */}
        <div className="flex flex-col items-center gap-2">
          <span className="text-[10px] font-black uppercase tracking-wider text-slate-600">
            Output ({conv.outRows}×{conv.outCols}) — click cell
          </span>
          {conv.outRows > 0 && conv.outCols > 0 ? (
            <div
              className="grid gap-1.5 p-2 bg-slate-50 border-2 border-brand-dark rounded-neo"
              style={{ gridTemplateColumns: `repeat(${conv.outCols}, minmax(0, 1fr))` }}
            >
              {conv.output.map((row, r) =>
                row.map((val, c) => {
                  const idx = r * conv.outCols + c;
                  const isFilled = idx <= safeIdx;
                  const isActive = idx === safeIdx;
                  return (
                    <button
                      key={`out-${r}-${c}`}
                      type="button"
                      onClick={() => {
                        setPlaying(false);
                        setStepIdx(idx);
                      }}
                      className={cn(
                        'w-11 h-11 flex items-center justify-center font-mono text-xs font-black rounded border-2 transition-all',
                        isActive
                          ? 'bg-amber-300 text-brand-dark border-brand-dark scale-105 shadow-[2px_2px_0px_0px_#330C2F]'
                          : isFilled
                            ? 'bg-[#F1D6FF] text-brand-dark border-brand-dark'
                            : 'bg-white text-slate-300 border-slate-200'
                      )}
                    >
                      {isFilled ? (Number.isInteger(val) ? val : val.toFixed(1)) : '·'}
                    </button>
                  );
                })
              )}
            </div>
          ) : (
            <div className="text-xs text-red-700 font-bold p-3 bg-red-50 border-2 border-red-400 rounded-neo">
              Kernel is larger than padded input!
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
