'use client';

import React, { useId } from 'react';
import { cn } from '@/lib/utils';
import RichText from '@/components/RichText';

interface Vector {
  x: number;
  y: number;
  label?: string;
  color?: string;
  width?: number;
}

interface Point {
  x: number;
  y: number;
  label?: string;
  color?: string;
  radius?: number;
}

interface Line {
  m: number; // slope
  c: number; // intercept
  label?: string;
  color?: string;
  width?: number;
  dashed?: boolean;
}

interface PolygonShape {
  points: [number, number][];
  color?: string;
  fill?: string;
  width?: number;
  label?: string;
}

interface Segment {
  from: [number, number];
  to: [number, number];
  color?: string;
  dashed?: boolean;
  width?: number;
  label?: string;
}

interface CircleShape {
  center: [number, number];
  radius: number;
  color?: string;
  dashed?: boolean;
  fill?: string;
  width?: number;
  label?: string;
}

export interface GeometryData {
  vectors?: Vector[];
  points?: Point[];
  lines?: Line[];
  polygons?: PolygonShape[];
  segments?: Segment[];
  circles?: CircleShape[];
  gridSize?: number; // default 10 (maps [-gridSize, gridSize] on both axes)
  range?: {
    x: [number, number];
    y: [number, number];
  };
  showGrid?: boolean;
  xAxisLabel?: string;
  yAxisLabel?: string;
}

interface GeometryVisualizerProps {
  data?: GeometryData;
  title?: string;
  className?: string;
}

export default function GeometryVisualizer({ data, title, className }: GeometryVisualizerProps) {
  const safeData = data ?? {};
  const markerId = useId();
  const clipId = useId();

  const gridSize = safeData.gridSize || 10;
  const xMin = safeData.range?.x?.[0] ?? -gridSize;
  const xMax = safeData.range?.x?.[1] ?? gridSize;
  const yMin = safeData.range?.y?.[0] ?? -gridSize;
  const yMax = safeData.range?.y?.[1] ?? gridSize;
  const showGrid = safeData.showGrid !== false;

  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;

  // Viewbox settings
  const size = 400;
  const padding = 40;
  const innerSize = size - padding * 2;

  const scaleX = innerSize / xSpan;
  const scaleY = innerSize / ySpan;

  const toScreenX = (x: number) => padding + (x - xMin) * scaleX;
  const toScreenY = (y: number) => size - padding - (y - yMin) * scaleY;

  // Choose clean integer tick step so large ranges don't draw hundreds of lines
  const pickStep = (span: number) => {
    if (span <= 20) return 1;
    if (span <= 50) return 2;
    if (span <= 100) return 5;
    return Math.ceil(span / 20);
  };

  const renderGrid = () => {
    if (!showGrid) return null;
    const gridLines: React.ReactNode[] = [];
    const xStep = pickStep(xSpan);
    const yStep = pickStep(ySpan);

    const startX = Math.ceil(xMin / xStep) * xStep;
    for (let x = startX; x <= xMax + 1e-9; x += xStep) {
      if (Math.abs(x) < 1e-9) continue;
      const px = toScreenX(x);
      gridLines.push(
        <line
          key={`v-${x}`}
          x1={px}
          y1={padding}
          x2={px}
          y2={size - padding}
          stroke="rgba(0,0,0,0.06)"
          strokeWidth="1"
        />
      );
    }

    const startY = Math.ceil(yMin / yStep) * yStep;
    for (let y = startY; y <= yMax + 1e-9; y += yStep) {
      if (Math.abs(y) < 1e-9) continue;
      const py = toScreenY(y);
      gridLines.push(
        <line
          key={`h-${y}`}
          x1={padding}
          y1={py}
          x2={size - padding}
          y2={py}
          stroke="rgba(0,0,0,0.06)"
          strokeWidth="1"
        />
      );
    }

    return gridLines;
  };

  const axisXInView = yMin <= 0 && yMax >= 0;
  const axisYInView = xMin <= 0 && xMax >= 0;

  return (
    <div
      className={cn(
        'bg-white border-3 border-brand-dark rounded-neo p-4 sm:p-6 shadow-[6px_6px_0px_0px_#330C2F] flex flex-col gap-4',
        className
      )}
    >
      {title && (
        <h4 className="text-[10px] font-black uppercase tracking-widest text-brand-dark/50 flex items-center gap-2">
          <div className="w-1.5 h-1.5 rounded-full bg-[#7B287D] shrink-0" />
          <RichText text={title} />
        </h4>
      )}

      <div className="relative aspect-square w-full max-w-[420px] mx-auto bg-slate-50/50 rounded-neo-sm border-2 border-brand-dark/10 overflow-hidden">
        <svg viewBox={`0 0 ${size} ${size}`} className="w-full h-full font-heading font-black">
          <defs>
            <clipPath id={clipId}>
              <rect x={padding} y={padding} width={innerSize} height={innerSize} />
            </clipPath>
            <marker
              id={markerId}
              markerWidth="10"
              markerHeight="7"
              refX="9"
              refY="3.5"
              orient="auto"
            >
              <polygon points="0 0, 10 3.5, 0 7" fill="currentColor" />
            </marker>
          </defs>

          {/* Grid */}
          {renderGrid()}

          {/* Border frame */}
          <rect
            x={padding}
            y={padding}
            width={innerSize}
            height={innerSize}
            fill="none"
            stroke="rgba(51, 12, 47, 0.1)"
            strokeWidth="1"
          />

          {/* Axes */}
          {axisXInView && (
            <line
              x1={padding}
              y1={toScreenY(0)}
              x2={size - padding}
              y2={toScreenY(0)}
              stroke="currentColor"
              strokeWidth="2"
              className="text-brand-dark/25"
            />
          )}
          {axisYInView && (
            <line
              x1={toScreenX(0)}
              y1={padding}
              x2={toScreenX(0)}
              y2={size - padding}
              stroke="currentColor"
              strokeWidth="2"
              className="text-brand-dark/25"
            />
          )}

          {/* Clipped geometric shapes */}
          <g clipPath={`url(#${clipId})`}>
            {/* Polygons */}
            {safeData.polygons?.map((poly, i) => {
              if (!poly.points || poly.points.length < 2) return null;
              const ptsAttr = poly.points
                .map(([px, py]) => `${toScreenX(px)},${toScreenY(py)}`)
                .join(' ');
              const cx =
                poly.points.reduce((acc, [px]) => acc + px, 0) / poly.points.length;
              const cy =
                poly.points.reduce((acc, [, py]) => acc + py, 0) / poly.points.length;

              return (
                <g key={`poly-${i}`}>
                  <polygon
                    points={ptsAttr}
                    fill={poly.fill || 'rgba(123, 40, 125, 0.12)'}
                    stroke={poly.color || '#7B287D'}
                    strokeWidth={poly.width || 2.5}
                    strokeLinejoin="round"
                  />
                  {poly.label && (
                    <text
                      x={toScreenX(cx)}
                      y={toScreenY(cy)}
                      textAnchor="middle"
                      dominantBaseline="middle"
                      fontSize="11"
                      fill={poly.color || '#330C2F'}
                    >
                      {poly.label}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Circles (uses ellipse so non-square range still maps true data radii) */}
            {safeData.circles?.map((circle, i) => {
              const cx = toScreenX(circle.center[0]);
              const cy = toScreenY(circle.center[1]);
              const rx = Math.abs(circle.radius * scaleX);
              const ry = Math.abs(circle.radius * scaleY);
              return (
                <g key={`circle-${i}`}>
                  <ellipse
                    cx={cx}
                    cy={cy}
                    rx={rx}
                    ry={ry}
                    fill={circle.fill || 'none'}
                    stroke={circle.color || '#7B287D'}
                    strokeWidth={circle.width || 2.5}
                    strokeDasharray={circle.dashed ? '6 4' : undefined}
                  />
                  {circle.label && (
                    <text
                      x={cx}
                      y={cy - ry - 6}
                      textAnchor="middle"
                      fontSize="11"
                      fill={circle.color || '#330C2F'}
                    >
                      {circle.label}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Infinite Lines: y = mx + c */}
            {safeData.lines?.map((line, i) => {
              const y1 = line.m * xMin + line.c;
              const y2 = line.m * xMax + line.c;
              const midX = (xMin + xMax) / 2;
              const midY = line.m * midX + line.c;

              return (
                <g key={`line-${i}`}>
                  <line
                    x1={toScreenX(xMin)}
                    y1={toScreenY(y1)}
                    x2={toScreenX(xMax)}
                    y2={toScreenY(y2)}
                    stroke={line.color || '#330C2F'}
                    strokeWidth={line.width || 2.5}
                    strokeDasharray={line.dashed ? '8 4' : undefined}
                  />
                  {line.label && (
                    <text
                      x={toScreenX(midX)}
                      y={toScreenY(midY) - 8}
                      textAnchor="middle"
                      fontSize="11"
                      fill={line.color || '#330C2F'}
                    >
                      {line.label}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Finite Segments */}
            {safeData.segments?.map((seg, i) => {
              const x1 = toScreenX(seg.from[0]);
              const y1 = toScreenY(seg.from[1]);
              const x2 = toScreenX(seg.to[0]);
              const y2 = toScreenY(seg.to[1]);
              return (
                <g key={`seg-${i}`}>
                  <line
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke={seg.color || '#330C2F'}
                    strokeWidth={seg.width || 2.5}
                    strokeDasharray={seg.dashed ? '6 4' : undefined}
                    strokeLinecap="round"
                  />
                  {seg.label && (
                    <text
                      x={(x1 + x2) / 2}
                      y={(y1 + y2) / 2 - 8}
                      textAnchor="middle"
                      fontSize="11"
                      fill={seg.color || '#330C2F'}
                    >
                      {seg.label}
                    </text>
                  )}
                </g>
              );
            })}
          </g>

          {/* Vectors (Arrows from origin) */}
          {safeData.vectors?.map((vec, i) => (
            <g key={`vec-${i}`} style={{ color: vec.color || '#7B287D' }}>
              <line
                x1={toScreenX(0)}
                y1={toScreenY(0)}
                x2={toScreenX(vec.x)}
                y2={toScreenY(vec.y)}
                stroke="currentColor"
                strokeWidth={vec.width || 3.5}
                markerEnd={`url(#${markerId})`}
              />
              {vec.label && (
                <text
                  x={toScreenX(vec.x)}
                  y={toScreenY(vec.y) - 10}
                  textAnchor="middle"
                  fontSize="11"
                  fill="currentColor"
                  className="drop-shadow-sm"
                >
                  {vec.label}
                </text>
              )}
            </g>
          ))}

          {/* Points */}
          {safeData.points?.map((pt, i) => (
            <g key={`pt-${i}`}>
              <circle
                cx={toScreenX(pt.x)}
                cy={toScreenY(pt.y)}
                r={pt.radius || 4}
                fill={pt.color || '#7B287D'}
                stroke="#330C2F"
                strokeWidth="1.5"
              />
              {pt.label && (
                <text
                  x={toScreenX(pt.x)}
                  y={toScreenY(pt.y) + (pt.radius || 4) + 13}
                  textAnchor="middle"
                  fontSize="10"
                  fill={pt.color || '#330C2F'}
                >
                  {pt.label}
                </text>
              )}
            </g>
          ))}
        </svg>

        {/* Axis Labels */}
        <div className="absolute bottom-2 right-1/2 translate-x-1/2 text-[9px] font-black uppercase tracking-widest text-brand-dark/35">
          {safeData.xAxisLabel || 'x-axis'}
        </div>
        <div className="absolute left-2 top-1/2 -rotate-90 origin-left -translate-y-1/2 text-[9px] font-black uppercase tracking-widest text-brand-dark/35">
          {safeData.yAxisLabel || 'y-axis'}
        </div>
      </div>
    </div>
  );
}
