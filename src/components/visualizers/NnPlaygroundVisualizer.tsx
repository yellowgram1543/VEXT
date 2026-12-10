'use client';

import React, { useState, useMemo, useRef, useEffect } from 'react';
import { Play, Pause, StepForward, RotateCcw, Brain, Plus, Minus } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import { generate2DDataset } from '@/lib/classical-ml';
import {
  type ActivationKind,
  type MlpNetwork,
  createMlp,
  evaluateMlpDataset,
  forwardMlp,
  trainMlpSteps,
} from '@/lib/deep-learning';

export interface NnPlaygroundData {
  dataset?: 'blobs' | 'moons' | 'circles' | 'xor';
  hiddenLayers?: number[];
  activation?: ActivationKind;
  learningRate?: number;
  editable?: Array<'hiddenLayers' | 'activation' | 'learningRate'>;
  seed?: number;
  instructions?: string;
}

const WORLD_MIN = -2.5;
const WORLD_MAX = 2.5;

function MiniNeuronHeatmap({
  net,
  layerIdx,
  neuronIdx,
}: {
  net: MlpNetwork;
  layerIdx: number;
  neuronIdx: number;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const res = 14;
    canvas.width = res;
    canvas.height = res;
    const img = ctx.createImageData(res, res);
    const span = WORLD_MAX - WORLD_MIN;

    for (let r = 0; r < res; r += 1) {
      const y = WORLD_MAX - ((r + 0.5) / res) * span;
      for (let c = 0; c < res; c += 1) {
        const x = WORLD_MIN + ((c + 0.5) / res) * span;
        const { activations } = forwardMlp(net, x, y);
        const raw = activations[layerIdx]?.[neuronIdx] ?? 0;
        // Map activation to [-1, 1]
        const norm =
          net.activation === 'sigmoid'
            ? raw * 2 - 1
            : Math.max(-1, Math.min(1, raw));
        const idx = (r * res + c) * 4;
        if (norm >= 0) {
          img.data[idx] = 123;
          img.data[idx + 1] = 40;
          img.data[idx + 2] = 125;
          img.data[idx + 3] = Math.round(35 + norm * 210);
        } else {
          img.data[idx] = 14;
          img.data[idx + 1] = 165;
          img.data[idx + 2] = 233;
          img.data[idx + 3] = Math.round(35 + Math.abs(norm) * 210);
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [net, layerIdx, neuronIdx]);

  return (
    <canvas
      ref={ref}
      className="w-8 h-8 rounded border-2 border-brand-dark bg-white shrink-0"
    />
  );
}

export default function NnPlaygroundVisualizer({
  data,
  title,
  className,
}: {
  data?: NnPlaygroundData;
  title?: string;
  className?: string;
}) {
  const datasetKind = data?.dataset ?? 'circles';
  const seed = data?.seed ?? 0;
  const initHidden = useMemo(
    () => (data?.hiddenLayers && data.hiddenLayers.length > 0 ? data.hiddenLayers : [4, 2]),
    [data]
  );
  const initAct: ActivationKind = data?.activation ?? 'tanh';
  const initLr = data?.learningRate ?? 0.03;
  const editableSet = new Set(data?.editable ?? ['hiddenLayers', 'activation', 'learningRate']);

  const { trainPoints, testPoints } = useMemo(() => {
    const all = generate2DDataset(datasetKind, 140, seed + 1);
    const tr = all.filter((_, i) => i % 4 !== 0);
    const te = all.filter((_, i) => i % 4 === 0);
    return { trainPoints: tr, testPoints: te };
  }, [datasetKind, seed]);

  const [hiddenLayers, setHiddenLayers] = useState<number[]>(() => [...initHidden]);
  const [activation, setActivation] = useState<ActivationKind>(initAct);
  const [lr, setLr] = useState<number>(initLr);
  const [net, setNet] = useState<MlpNetwork>(() => createMlp(initHidden, initAct, seed));
  const [epoch, setEpoch] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [lossHistory, setLossHistory] = useState<
    Array<{ epoch: number; trainLoss: number; testLoss: number }>
  >(() => {
    const initNet = createMlp(initHidden, initAct, seed);
    return [
      {
        epoch: 0,
        trainLoss: evaluateMlpDataset(initNet, trainPoints).loss,
        testLoss: evaluateMlpDataset(initNet, testPoints).loss,
      },
    ];
  });

  const outCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const rebuildNetwork = (nextHidden: number[], nextAct: ActivationKind) => {
    setPlaying(false);
    const fresh = createMlp(nextHidden, nextAct, seed);
    setHiddenLayers(nextHidden);
    setActivation(nextAct);
    setNet(fresh);
    setEpoch(0);
    setLossHistory([
      {
        epoch: 0,
        trainLoss: evaluateMlpDataset(fresh, trainPoints).loss,
        testLoss: evaluateMlpDataset(fresh, testPoints).loss,
      },
    ]);
  };

  const runBatch = (steps: number) => {
    setNet((prevNet) => {
      const res = trainMlpSteps(prevNet, trainPoints, testPoints, lr, steps);
      const last = res.history[res.history.length - 1];
      if (last) {
        setEpoch((ep) => {
          const nextEp = ep + steps;
          setLossHistory((hist) => [
            ...hist.slice(-119),
            { epoch: nextEp, trainLoss: last.trainLoss, testLoss: last.testLoss },
          ]);
          return nextEp;
        });
      }
      return res.network;
    });
  };

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      runBatch(4);
    }, 60);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, lr, trainPoints, testPoints]);

  // Paint output decision boundary canvas
  useEffect(() => {
    const canvas = outCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const res = 44;
    canvas.width = res;
    canvas.height = res;
    const img = ctx.createImageData(res, res);
    const span = WORLD_MAX - WORLD_MIN;

    for (let r = 0; r < res; r += 1) {
      const y = WORLD_MAX - ((r + 0.5) / res) * span;
      for (let c = 0; c < res; c += 1) {
        const x = WORLD_MIN + ((c + 0.5) / res) * span;
        const p = forwardMlp(net, x, y).prob;
        const idx = (r * res + c) * 4;
        const conf = Math.abs(p - 0.5) * 2;
        if (conf < 0.06) {
          img.data[idx] = 51;
          img.data[idx + 1] = 12;
          img.data[idx + 2] = 47;
          img.data[idx + 3] = 150;
        } else if (p >= 0.5) {
          img.data[idx] = 123;
          img.data[idx + 1] = 40;
          img.data[idx + 2] = 125;
          img.data[idx + 3] = Math.round(45 + conf * 120);
        } else {
          img.data[idx] = 14;
          img.data[idx + 1] = 165;
          img.data[idx + 2] = 233;
          img.data[idx + 3] = Math.round(45 + conf * 110);
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [net]);

  const metrics = useMemo(() => {
    const tr = evaluateMlpDataset(net, trainPoints);
    const te = evaluateMlpDataset(net, testPoints);
    return { tr, te };
  }, [net, trainPoints, testPoints]);

  // Compute coordinates for network edge SVG overlay
  const layerDims = [2, ...hiddenLayers, 1];
  const diagW = 360;
  const diagH = 220;
  const colX = (l: number) =>
    36 + (l / Math.max(1, layerDims.length - 1)) * (diagW - 72);
  const nodeY = (count: number, idx: number) =>
    ((idx + 1) / (count + 1)) * diagH;

  const outSize = 240;
  const toPx = (x: number) => ((x - WORLD_MIN) / (WORLD_MAX - WORLD_MIN)) * outSize;
  const toPy = (y: number) => ((WORLD_MAX - y) / (WORLD_MAX - WORLD_MIN)) * outSize;

  // Loss curve SVG
  const lW = 240;
  const lH = 95;
  const maxLoss = Math.max(
    0.8,
    ...lossHistory.map((h) => Math.max(h.trainLoss, h.testLoss))
  );
  const maxEp = Math.max(1, lossHistory[lossHistory.length - 1]?.epoch ?? 1);
  const trainPath = lossHistory
    .map(
      (h, i) =>
        `${i === 0 ? 'M' : 'L'} ${(8 + (h.epoch / maxEp) * (lW - 16)).toFixed(1)},${(
          lH -
          10 -
          (Math.min(h.trainLoss, maxLoss) / maxLoss) * (lH - 20)
        ).toFixed(1)}`
    )
    .join(' ');
  const testPath = lossHistory
    .map(
      (h, i) =>
        `${i === 0 ? 'M' : 'L'} ${(8 + (h.epoch / maxEp) * (lW - 16)).toFixed(1)},${(
          lH -
          10 -
          (Math.min(h.testLoss, maxLoss) / maxLoss) * (lH - 20)
        ).toFixed(1)}`
    )
    .join(' ');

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
          <Brain className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Neural Network Playground'}
          </span>
        </div>
        <span className="text-[10px] font-mono font-black uppercase px-2 py-0.5 bg-white border-2 border-brand-dark rounded">
          {datasetKind} · Epoch {epoch}
        </span>
      </div>

      {data?.instructions && (
        <div className="px-5 py-2.5 bg-slate-50 border-b-2 border-brand-dark/15 text-xs text-slate-700">
          <RichText text={data.instructions} />
        </div>
      )}

      {/* Top Controls Bar */}
      <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          className="px-3.5 py-1.5 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo font-heading font-black text-xs uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {playing ? 'Pause' : 'Train'}
        </button>

        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            runBatch(5);
          }}
          className="px-2.5 py-1.5 bg-white text-brand-dark border-2 border-brand-dark rounded-neo text-xs font-black flex items-center gap-1 hover:bg-[#F1D6FF]"
        >
          <StepForward className="w-3.5 h-3.5" /> +5 Epochs
        </button>

        <button
          type="button"
          onClick={() => {
            setLr(initLr);
            rebuildNetwork([...initHidden], initAct);
          }}
          aria-label="Reset neural network playground"
          className="p-1.5 bg-white text-brand-dark border-2 border-brand-dark rounded-neo hover:bg-slate-100"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>

        {editableSet.has('activation') && (
          <div className="flex items-center gap-1.5 text-xs">
            <span className="font-black uppercase text-[10px] text-slate-500">Act:</span>
            {(['tanh', 'relu', 'sigmoid'] as const).map((a) => (
              <button
                key={a}
                type="button"
                onClick={() => rebuildNetwork(hiddenLayers, a)}
                className={cn(
                  'px-2 py-0.5 text-[10px] font-black uppercase border-2 border-brand-dark rounded',
                  activation === a ? 'bg-brand-dark text-white' : 'bg-white text-brand-dark'
                )}
              >
                {a}
              </button>
            ))}
          </div>
        )}

        {editableSet.has('learningRate') && (
          <label className="flex items-center gap-1.5 text-xs ml-auto">
            <span className="font-black uppercase text-[10px] text-slate-500">LR:</span>
            <select
              value={lr}
              onChange={(e) => setLr(parseFloat(e.target.value))}
              aria-label="Learning rate"
              className="px-2 py-1 text-xs font-mono font-bold border-2 border-brand-dark rounded bg-white"
            >
              {[0.003, 0.01, 0.03, 0.1, 0.3].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left: Network Architecture + Weight Edges + Mini Heatmaps */}
        <div className="lg:col-span-7 space-y-3">
          {editableSet.has('hiddenLayers') && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-[10px] font-black uppercase text-slate-600">
                Hidden Layers ({hiddenLayers.length}):
              </span>
              <button
                type="button"
                disabled={hiddenLayers.length >= 3}
                onClick={() => rebuildNetwork([...hiddenLayers, 3], activation)}
                className="px-2 py-0.5 border-2 border-brand-dark rounded bg-white text-[10px] font-black disabled:opacity-40 flex items-center gap-0.5"
              >
                <Plus className="w-3 h-3" /> Layer
              </button>
              <button
                type="button"
                disabled={hiddenLayers.length <= 1}
                onClick={() => rebuildNetwork(hiddenLayers.slice(0, -1), activation)}
                className="px-2 py-0.5 border-2 border-brand-dark rounded bg-white text-[10px] font-black disabled:opacity-40 flex items-center gap-0.5"
              >
                <Minus className="w-3 h-3" /> Layer
              </button>
              {hiddenLayers.map((cnt, hIdx) => (
                <div
                  key={hIdx}
                  className="inline-flex items-center gap-1 px-2 py-0.5 bg-slate-50 border border-brand-dark/30 rounded text-[10px] font-mono font-bold"
                >
                  <span>H{hIdx + 1}:</span>
                  <button
                    type="button"
                    aria-label={`Decrease neurons in hidden layer ${hIdx + 1}`}
                    disabled={cnt <= 1}
                    onClick={() =>
                      rebuildNetwork(
                        hiddenLayers.map((v, i) => (i === hIdx ? v - 1 : v)),
                        activation
                      )
                    }
                    className="px-1 border border-brand-dark/40 rounded bg-white disabled:opacity-30"
                  >
                    −
                  </button>
                  <span>{cnt}</span>
                  <button
                    type="button"
                    aria-label={`Increase neurons in hidden layer ${hIdx + 1}`}
                    disabled={cnt >= 6}
                    onClick={() =>
                      rebuildNetwork(
                        hiddenLayers.map((v, i) => (i === hIdx ? v + 1 : v)),
                        activation
                      )
                    }
                    className="px-1 border border-brand-dark/40 rounded bg-white disabled:opacity-30"
                  >
                    +
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Weight edges SVG */}
          <div className="bg-slate-50 border-2 border-brand-dark rounded-neo p-3">
            <svg
              viewBox={`0 0 ${diagW} ${diagH}`}
              className="w-full h-auto"
              role="img"
              aria-label="Neural network weights diagram"
            >
              {net.layers.map((layer, lIdx) =>
                Array.from({ length: layer.outDim }).map((_, o) =>
                  Array.from({ length: layer.inDim }).map((__, i) => {
                    const w = layer.weights[o * layer.inDim + i];
                    const strokeW = Math.max(0.6, Math.min(4.2, Math.abs(w) * 1.6));
                    return (
                      <line
                        key={`w-${lIdx}-${i}-${o}`}
                        x1={colX(lIdx)}
                        y1={nodeY(layer.inDim, i)}
                        x2={colX(lIdx + 1)}
                        y2={nodeY(layer.outDim, o)}
                        stroke={w >= 0 ? '#7B287D' : '#0EA5E9'}
                        strokeWidth={strokeW}
                        opacity={Math.min(0.95, 0.25 + Math.abs(w) * 0.45)}
                      />
                    );
                  })
                )
              )}

              {/* Nodes */}
              {layerDims.map((count, lIdx) =>
                Array.from({ length: count }).map((_, nIdx) => (
                  <g key={`n-${lIdx}-${nIdx}`} transform={`translate(${colX(lIdx)}, ${nodeY(count, nIdx)})`}>
                    <circle
                      r={lIdx === 0 || lIdx === layerDims.length - 1 ? 13 : 11}
                      fill={lIdx === 0 ? '#A7C7E7' : lIdx === layerDims.length - 1 ? '#F1D6FF' : '#FFFFFF'}
                      stroke="#330C2F"
                      strokeWidth={2}
                    />
                    <text
                      y={3.5}
                      textAnchor="middle"
                      className="fill-brand-dark text-[9px] font-black font-mono"
                    >
                      {lIdx === 0
                        ? nIdx === 0
                          ? 'x₁'
                          : 'x₂'
                        : lIdx === layerDims.length - 1
                          ? 'ŷ'
                          : `h${nIdx + 1}`}
                    </text>
                  </g>
                ))
              )}
            </svg>

            {/* Hidden neuron mini heat-maps */}
            <div className="mt-3 pt-3 border-t border-brand-dark/15 space-y-2">
              <div className="text-[10px] font-black uppercase tracking-wider text-slate-600">
                Hidden Neuron Feature Heat-Maps
              </div>
              <div className="flex flex-wrap gap-3">
                {hiddenLayers.map((cnt, hIdx) => (
                  <div key={hIdx} className="flex items-center gap-1.5 bg-white px-2.5 py-1.5 rounded border border-brand-dark/20">
                    <span className="text-[9px] font-black text-slate-500 mr-1">L{hIdx + 1}</span>
                    {Array.from({ length: cnt }).map((_, nIdx) => (
                      <MiniNeuronHeatmap
                        key={`${hIdx}-${nIdx}`}
                        net={net}
                        layerIdx={hIdx + 1}
                        neuronIdx={nIdx}
                      />
                    ))}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Output Decision Region + Loss Curve */}
        <div className="lg:col-span-5 space-y-4">
          <div className="relative w-full max-w-[260px] mx-auto aspect-square border-3 border-brand-dark rounded-neo overflow-hidden bg-white">
            <canvas ref={outCanvasRef} className="absolute inset-0 w-full h-full" />
            <svg viewBox={`0 0 ${outSize} ${outSize}`} className="relative z-10 w-full h-full">
              {trainPoints.map((pt, i) => (
                <circle
                  key={`tr-${i}`}
                  cx={toPx(pt.x)}
                  cy={toPy(pt.y)}
                  r={3.5}
                  fill={pt.label === 1 ? '#7B287D' : '#0EA5E9'}
                  stroke="#FFFFFF"
                  strokeWidth={1.1}
                />
              ))}
              {testPoints.map((pt, i) => (
                <circle
                  key={`te-${i}`}
                  cx={toPx(pt.x)}
                  cy={toPy(pt.y)}
                  r={3.5}
                  fill={pt.label === 1 ? '#7B287D' : '#0EA5E9'}
                  stroke="#330C2F"
                  strokeWidth={1.6}
                />
              ))}
            </svg>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center text-xs">
            <div className="p-2 bg-[#F1D6FF]/50 border-2 border-brand-dark rounded-neo">
              <div className="text-[9px] font-black uppercase text-[#7B287D]">Train Loss</div>
              <div className="font-mono font-black">{metrics.tr.loss.toFixed(3)}</div>
            </div>
            <div className="p-2 bg-sky-50 border-2 border-brand-dark rounded-neo">
              <div className="text-[9px] font-black uppercase text-sky-800">Test Loss</div>
              <div className="font-mono font-black">{metrics.te.loss.toFixed(3)}</div>
            </div>
            <div className="p-2 bg-emerald-50 border-2 border-brand-dark rounded-neo">
              <div className="text-[9px] font-black uppercase text-emerald-800">Test Acc</div>
              <div className="font-mono font-black">{(metrics.te.accuracy * 100).toFixed(0)}%</div>
            </div>
          </div>

          <div>
            <div className="text-[10px] font-black uppercase tracking-wider text-slate-600 mb-1">
              Train (purple) vs Test (blue) Loss
            </div>
            <svg viewBox={`0 0 ${lW} ${lH}`} className="w-full h-auto bg-white border-2 border-brand-dark rounded-neo">
              <path d={trainPath} fill="none" stroke="#7B287D" strokeWidth={2.2} />
              <path d={testPath} fill="none" stroke="#0EA5E9" strokeWidth={2} strokeDasharray="4 3" />
            </svg>
          </div>
        </div>
      </div>
    </div>
  );
}
