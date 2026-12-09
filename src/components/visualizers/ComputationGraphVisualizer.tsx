'use client';

import React, { useState, useMemo, useId } from 'react';
import { RotateCcw, ArrowRight, ArrowLeft, GitBranch } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  evaluateComputationGraph,
  type CompGraphNodeSpec,
} from '@/lib/computation-graph';

export interface ComputationGraphData {
  nodes?: CompGraphNodeSpec[];
  mode?: 'forward-then-backward' | 'interactive';
  instructions?: string;
}

export default function ComputationGraphVisualizer({
  data,
  title,
  className,
}: {
  data?: ComputationGraphData;
  title?: string;
  className?: string;
}) {
  const specs = useMemo(() => (Array.isArray(data?.nodes) ? data.nodes : []), [data]);
  const markerId = useId();

  const [inputs, setInputs] = useState<Record<string, number>>(() => {
    const init: Record<string, number> = {};
    for (const n of specs) {
      if (n.op === 'input') init[n.id] = n.value ?? 0;
    }
    return init;
  });

  // Number of forward nodes revealed (0..order.length) and backward nodes revealed (0..order.length)
  const [forwardCount, setForwardCount] = useState(0);
  const [backwardCount, setBackwardCount] = useState(0);

  const evalResult = useMemo(
    () => evaluateComputationGraph(specs, inputs),
    [specs, inputs]
  );

  const { order, nodes, edges } = evalResult;
  const total = order.length;

  // Compute left-to-right column layout by depth
  const layout = useMemo(() => {
    const byDepth = new Map<number, string[]>();
    let maxDepth = 0;
    for (const id of order) {
      const d = nodes[id].depth;
      if (d > maxDepth) maxDepth = d;
      const arr = byDepth.get(d) || [];
      arr.push(id);
      byDepth.set(d, arr);
    }

    const colW = 148;
    const rowH = 92;
    const padX = 76;
    const padY = 58;
    let maxRows = 1;
    byDepth.forEach((arr) => {
      if (arr.length > maxRows) maxRows = arr.length;
    });

    const width = Math.max(460, padX * 2 + maxDepth * colW);
    const height = Math.max(220, padY * 2 + (maxRows - 1) * rowH);

    const pos: Record<string, { x: number; y: number }> = {};
    byDepth.forEach((ids, depth) => {
      const colHeight = (ids.length - 1) * rowH;
      const startY = height / 2 - colHeight / 2;
      ids.forEach((id, r) => {
        pos[id] = { x: padX + depth * colW, y: startY + r * rowH };
      });
    });

    return { width, height, pos };
  }, [order, nodes]);

  const forwardRevealed = new Set(order.slice(0, forwardCount));
  const backwardRevealed = new Set(order.slice(Math.max(0, total - backwardCount)));

  const handleReset = () => {
    const reset: Record<string, number> = {};
    for (const n of specs) {
      if (n.op === 'input') reset[n.id] = n.value ?? 0;
    }
    setInputs(reset);
    setForwardCount(0);
    setBackwardCount(0);
  };

  if (total === 0) {
    return process.env.NODE_ENV !== 'production' ? (
      <div className="my-4 font-code text-xs text-slate-400">missing: visualizerData.nodes</div>
    ) : null;
  }

  const inputNodes = specs.filter((n) => n.op === 'input');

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
            <GitBranch className="w-4 h-4 text-[#7B287D]" aria-hidden="true" />
            <RichText text={title || 'Computation Graph (Forward & Backprop)'} />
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
          aria-label="Reset computation graph"
          className="px-3 py-1.5 bg-slate-100 hover:bg-[#F1D6FF] border-2 border-brand-dark rounded-neo-sm text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" /> Reset
        </button>
      </div>

      {/* Editable inputs */}
      {inputNodes.length > 0 && (
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/50">
            Inputs:
          </span>
          {inputNodes.map((n) => (
            <label
              key={n.id}
              className="inline-flex items-center gap-2 px-3 py-1.5 bg-slate-50 border-2 border-brand-dark rounded-neo-sm text-xs font-code font-bold"
            >
              <span className="text-[#7B287D]">{n.id} =</span>
              <input
                type="number"
                step="0.5"
                value={inputs[n.id] ?? n.value ?? 0}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v)) {
                    setInputs((prev) => ({ ...prev, [n.id]: v }));
                  }
                }}
                className="w-16 bg-white border border-brand-dark/30 rounded px-1.5 py-0.5 text-center font-code"
              />
            </label>
          ))}
        </div>
      )}

      {/* Responsive SVG Graph */}
      <div className="w-full overflow-x-auto bg-slate-50 border-2 border-brand-dark/15 rounded-neo-sm p-2">
        <svg
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          className="w-full min-w-[420px] h-auto block"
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
              <polygon points="0 0, 8 3, 0 6" fill="#330C2F" />
            </marker>
          </defs>

          {/* Edges + local derivative labels */}
          {edges.map((edge, idx) => {
            const p1 = layout.pos[edge.from];
            const p2 = layout.pos[edge.to];
            if (!p1 || !p2) return null;
            const x1 = p1.x + 36;
            const y1 = p1.y;
            const x2 = p2.x - 36;
            const y2 = p2.y;
            const showGrad = backwardRevealed.has(edge.from) && backwardRevealed.has(edge.to);
            return (
              <g key={idx}>
                <line
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke={showGrad ? '#E07A5F' : '#330C2F'}
                  strokeWidth={showGrad ? 2.5 : 1.8}
                  opacity={showGrad ? 0.95 : 0.45}
                  markerEnd={`url(#${markerId})`}
                />
                {showGrad && (
                  <text
                    x={(x1 + x2) / 2}
                    y={(y1 + y2) / 2 - 7}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="bold"
                    fontFamily="monospace"
                    fill="#E07A5F"
                  >
                    ∂={edge.localGrad.toFixed(2)}
                  </text>
                )}
              </g>
            );
          })}

          {/* Nodes */}
          {order.map((id) => {
            const node = nodes[id];
            const pt = layout.pos[id];
            const showVal = node.op === 'input' || forwardRevealed.has(id);
            const showGrad = backwardRevealed.has(id);

            return (
              <g key={id} transform={`translate(${pt.x}, ${pt.y})`}>
                <rect
                  x="-36"
                  y="-24"
                  width="72"
                  height="48"
                  rx="8"
                  fill={showGrad ? '#FEF2F2' : showVal ? '#F1D6FF' : '#ffffff'}
                  stroke="#330C2F"
                  strokeWidth="2.5"
                />
                <text
                  x="0"
                  y="-6"
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="900"
                  fill="#330C2F"
                >
                  {node.label}
                </text>
                <text
                  x="0"
                  y="10"
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="monospace"
                  fontWeight="bold"
                  fill="#7B287D"
                >
                  {showVal ? `v=${node.value.toFixed(2)}` : 'v=?'}
                </text>
                {showGrad && (
                  <text
                    x="0"
                    y="38"
                    textAnchor="middle"
                    fontSize="10"
                    fontFamily="monospace"
                    fontWeight="900"
                    fill="#dc2626"
                  >
                    g={node.grad.toFixed(2)}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Forward / Backward Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t-2 border-brand-dark/10">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={forwardCount >= total}
            onClick={() => setForwardCount((c) => Math.min(total, c + 1))}
            className="px-4 py-2 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1.5 disabled:opacity-35 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            Forward <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            disabled={forwardCount < total || backwardCount >= total}
            onClick={() => setBackwardCount((c) => Math.min(total, c + 1))}
            className="px-4 py-2 bg-[#E07A5F] text-white border-2 border-brand-dark rounded-neo-sm text-xs font-black uppercase tracking-widest flex items-center gap-1.5 disabled:opacity-35 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" /> Backward
          </button>
        </div>

        <button
          type="button"
          onClick={() => {
            setForwardCount(total);
            setBackwardCount(total);
          }}
          className="text-xs font-black uppercase tracking-widest text-brand-dark/55 hover:text-[#7B287D] underline underline-offset-4"
        >
          Show full forward + backward
        </button>
      </div>
    </div>
  );
}
