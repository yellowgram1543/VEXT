'use client';

import React, { useState, useMemo, useEffect } from 'react';
import { GitFork, Play, RotateCcw, StepForward } from 'lucide-react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';
import {
  type DecisionTreeNode,
  layoutDecisionTree,
  traceTreePrediction,
} from '@/lib/clustering';

export interface TreeViewerData {
  tree?: DecisionTreeNode;
  predict?: Record<string, number>;
  instructions?: string;
}

const DEFAULT_TREE: DecisionTreeNode = {
  feature: 'x',
  threshold: 0,
  samples: 10,
  gini: 0.5,
  left: { leaf: true, class: 'A', samples: 5, gini: 0 },
  right: { leaf: true, class: 'B', samples: 5, gini: 0 },
};

export default function TreeViewerVisualizer({
  data,
  title,
  className,
}: {
  data?: TreeViewerData;
  title?: string;
  className?: string;
}) {
  const root = data?.tree ?? DEFAULT_TREE;
  const initPredict = useMemo(() => data?.predict ?? null, [data]);

  const [sample, setSample] = useState<Record<string, number> | null>(() =>
    initPredict ? { ...initPredict } : null
  );
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());
  const [visibleSteps, setVisibleSteps] = useState<number>(initPredict ? 99 : 0);
  const [animating, setAnimating] = useState<boolean>(false);

  const trace = useMemo(
    () => (sample ? traceTreePrediction(root, sample) : null),
    [root, sample]
  );

  const totalPathLen = trace?.pathIds.length ?? 0;
  const activeStepCount = Math.min(visibleSteps, totalPathLen);
  const highlightedIds = useMemo(
    () => new Set(trace ? trace.pathIds.slice(0, activeStepCount) : []),
    [trace, activeStepCount]
  );

  useEffect(() => {
    if (!animating || !trace) return;
    const targetLen = trace.pathIds.length;
    const timer = window.setTimeout(() => {
      setVisibleSteps((v) => {
        const next = Math.min(targetLen, v + 1);
        if (next >= targetLen) setAnimating(false);
        return next;
      });
    }, 650);
    return () => window.clearTimeout(timer);
  }, [animating, visibleSteps, trace]);

  const layout = useMemo(() => layoutDecisionTree(root, collapsed), [root, collapsed]);
  const nodeById = useMemo(() => {
    const map = new Map<string, (typeof layout.nodes)[number]>();
    for (const n of layout.nodes) map.set(n.id, n);
    return map;
  }, [layout.nodes]);

  const toggleCollapse = (id: string) => {
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const reset = () => {
    setCollapsed(new Set());
    setSample(initPredict ? { ...initPredict } : null);
    setAnimating(false);
    setVisibleSteps(initPredict ? 99 : 0);
  };

  const startAnimate = () => {
    setCollapsed(new Set());
    setVisibleSteps(1);
    setAnimating(true);
  };

  const boxW = 148;
  const boxH = 66;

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
          <GitFork className="w-4 h-4 text-[#7B287D] shrink-0" />
          <span className="font-heading font-black text-sm uppercase tracking-wider text-brand-dark truncate">
            {title ? <RichText text={title} /> : 'Decision Tree Viewer'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {trace && (
            <>
              <button
                type="button"
                onClick={startAnimate}
                className="px-3 py-1 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo text-[10px] font-black uppercase flex items-center gap-1"
              >
                <Play className="w-3 h-3" /> Trace
              </button>
              <button
                type="button"
                onClick={() => {
                  setAnimating(false);
                  setVisibleSteps((v) => Math.min(totalPathLen, (v >= totalPathLen ? 0 : v) + 1));
                }}
                aria-label="Step through prediction path"
                className="px-2 py-1 bg-white text-brand-dark border-2 border-brand-dark rounded-neo text-[10px] font-black flex items-center gap-1"
              >
                <StepForward className="w-3 h-3" /> Step
              </button>
            </>
          )}
          <button
            type="button"
            onClick={reset}
            aria-label="Reset tree view"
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

      {/* Editable sample bar if `predict` is provided */}
      {sample && trace && (
        <div className="px-5 py-3 bg-slate-50 border-b-2 border-brand-dark/20 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-[10px] font-black uppercase tracking-wider text-slate-600">
              Query Input:
            </span>
            {Object.entries(sample).map(([feat, val]) => (
              <label key={feat} className="inline-flex items-center gap-1.5 text-xs font-mono font-bold">
                <span className="text-brand-dark">{feat} =</span>
                <input
                  type="number"
                  step={0.1}
                  value={val}
                  onChange={(e) => {
                    const num = parseFloat(e.target.value);
                    if (!Number.isFinite(num)) return;
                    setSample((prev) => (prev ? { ...prev, [feat]: num } : prev));
                    setVisibleSteps(99);
                  }}
                  aria-label={`Query feature ${feat}`}
                  className="w-16 px-1.5 py-0.5 border-2 border-brand-dark rounded bg-white text-center text-xs font-mono"
                />
              </label>
            ))}
          </div>

          {trace.predictedClass !== null && activeStepCount >= totalPathLen && (
            <span className="px-3 py-1 bg-emerald-100 border-2 border-emerald-700 text-emerald-950 rounded-neo text-xs font-black">
              Predicted: {String(trace.predictedClass)}
            </span>
          )}
        </div>
      )}

      {/* Top-down Tree SVG */}
      <div className="p-4 overflow-x-auto">
        <svg
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          className="w-full h-auto min-w-[340px] mx-auto select-none"
          role="img"
          aria-label="Top-down decision tree diagram"
        >
          {/* Edges */}
          {layout.nodes.map((n) => {
            if (!n.parentId) return null;
            const parent = nodeById.get(n.parentId);
            if (!parent) return null;
            const isHot = highlightedIds.has(parent.id) && highlightedIds.has(n.id);
            const x1 = parent.x;
            const y1 = parent.y + boxH / 2;
            const x2 = n.x;
            const y2 = n.y - boxH / 2;
            const midY = (y1 + y2) / 2;

            return (
              <g key={`edge-${n.id}`}>
                <path
                  d={`M ${x1},${y1} C ${x1},${midY} ${x2},${midY} ${x2},${y2}`}
                  fill="none"
                  stroke={isHot ? '#7B287D' : '#94A3B8'}
                  strokeWidth={isHot ? 3.5 : 2}
                />
                <rect
                  x={(x1 + x2) / 2 - 14}
                  y={midY - 9}
                  width={28}
                  height={16}
                  rx={4}
                  fill={isHot ? '#7B287D' : '#FFFFFF'}
                  stroke="#330C2F"
                  strokeWidth={1}
                />
                <text
                  x={(x1 + x2) / 2}
                  y={midY + 2.5}
                  textAnchor="middle"
                  className={cn(
                    'text-[9px] font-black font-mono',
                    isHot ? 'fill-white' : 'fill-brand-dark'
                  )}
                >
                  {n.branch === 'left' ? 'Yes' : 'No'}
                </text>
              </g>
            );
          })}

          {/* Nodes */}
          {layout.nodes.map((item) => {
            const { node, x, y, id, hasChildren, isCollapsed } = item;
            const isLeaf = Boolean(node.leaf || !hasChildren);
            const isHot = highlightedIds.has(id);

            return (
              <g
                key={id}
                transform={`translate(${x - boxW / 2}, ${y - boxH / 2})`}
                onClick={() => {
                  if (hasChildren) toggleCollapse(id);
                }}
                className={hasChildren ? 'cursor-pointer' : undefined}
              >
                <rect
                  width={boxW}
                  height={boxH}
                  rx={8}
                  fill={
                    isLeaf
                      ? isHot
                        ? '#D1FAE5'
                        : '#F1D6FF'
                      : isHot
                        ? '#FEF3C7'
                        : '#FFFFFF'
                  }
                  stroke={isHot ? '#7B287D' : '#330C2F'}
                  strokeWidth={isHot ? 3 : 2}
                />

                {isLeaf ? (
                  <>
                    <text
                      x={boxW / 2}
                      y={24}
                      textAnchor="middle"
                      className="fill-brand-dark text-[11px] font-black"
                    >
                      {String(node.class ?? 'Leaf')}
                    </text>
                    <text
                      x={boxW / 2}
                      y={42}
                      textAnchor="middle"
                      className="fill-slate-600 text-[9px] font-mono font-bold"
                    >
                      {node.samples !== undefined ? `n=${node.samples}` : ''}
                      {node.gini !== undefined ? ` · gini=${node.gini.toFixed(2)}` : ''}
                    </text>
                  </>
                ) : (
                  <>
                    <text
                      x={boxW / 2}
                      y={23}
                      textAnchor="middle"
                      className="fill-brand-dark text-[10px] font-black font-mono"
                    >
                      {node.feature} ≤ {node.threshold}
                    </text>
                    <text
                      x={boxW / 2}
                      y={40}
                      textAnchor="middle"
                      className="fill-slate-600 text-[9px] font-mono"
                    >
                      {node.samples !== undefined ? `n=${node.samples}` : ''}
                      {node.gini !== undefined ? ` · gini=${node.gini.toFixed(2)}` : ''}
                    </text>
                    <text
                      x={boxW / 2}
                      y={56}
                      textAnchor="middle"
                      className="fill-[#7B287D] text-[8px] font-black uppercase"
                    >
                      {isCollapsed ? '+ expand' : '− collapse'}
                    </text>
                  </>
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
