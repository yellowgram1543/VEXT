/**
 * Pure deterministic 2D optimization engine for V11 (`optimizer-race`).
 * Supports built-in surfaces (`bowl`, `elongated`, `rosenbrock`, `saddle`, `himmelblau`)
 * and safe custom mathjs expressions, plus GD, Momentum, and Adam with optional SGD noise.
 */

import { buildGradient2D, safeEvalNumber } from '@/lib/safe-math';
import { createSeededRng, sampleStandardNormal } from '@/lib/probability-lab';

export type BuiltinSurfaceName = 'bowl' | 'elongated' | 'rosenbrock' | 'saddle' | 'himmelblau';
export type OptimizerKind = 'gd' | 'momentum' | 'adam';

export interface OptimizerConfig {
  type: OptimizerKind;
  lr: number;
  beta?: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  label?: string;
  color?: string;
}

export interface SurfaceDefinition {
  name: string;
  formulaLabel: string;
  xRange: [number, number];
  yRange: [number, number];
  useLogContours: boolean;
  minima: Array<[number, number]>;
  f: (x: number, y: number) => number | null;
  grad: (x: number, y: number) => [number, number] | null;
}

export const BUILTIN_SURFACES: Record<BuiltinSurfaceName, SurfaceDefinition> = {
  bowl: {
    name: 'bowl',
    formulaLabel: 'f(x, y) = x² + y²',
    xRange: [-3, 3],
    yRange: [-3, 3],
    useLogContours: false,
    minima: [[0, 0]],
    f: (x, y) => x * x + y * y,
    grad: (x, y) => [2 * x, 2 * y],
  },
  elongated: {
    name: 'elongated',
    formulaLabel: 'f(x, y) = x² + 10y²',
    xRange: [-3, 3],
    yRange: [-3, 3],
    useLogContours: true,
    minima: [[0, 0]],
    f: (x, y) => x * x + 10 * y * y,
    grad: (x, y) => [2 * x, 20 * y],
  },
  rosenbrock: {
    name: 'rosenbrock',
    formulaLabel: 'f(x, y) = (1 - x)² + 100(y - x²)²',
    xRange: [-2.2, 2.2],
    yRange: [-1, 3.2],
    useLogContours: true,
    minima: [[1, 1]],
    f: (x, y) => (1 - x) * (1 - x) + 100 * (y - x * x) * (y - x * x),
    grad: (x, y) => [
      -2 * (1 - x) - 400 * x * (y - x * x),
      200 * (y - x * x),
    ],
  },
  saddle: {
    name: 'saddle',
    formulaLabel: 'f(x, y) = x² - y²',
    xRange: [-3, 3],
    yRange: [-3, 3],
    useLogContours: false,
    minima: [],
    f: (x, y) => x * x - y * y,
    grad: (x, y) => [2 * x, -2 * y],
  },
  himmelblau: {
    name: 'himmelblau',
    formulaLabel: 'f(x, y) = (x² + y - 11)² + (x + y² - 7)²',
    xRange: [-5, 5],
    yRange: [-5, 5],
    useLogContours: true,
    minima: [
      [3, 2],
      [-2.805118, 3.131312],
      [-3.77931, -3.283186],
      [3.584428, -1.848126],
    ],
    f: (x, y) => {
      const a = x * x + y - 11;
      const b = x + y * y - 7;
      return a * a + b * b;
    },
    grad: (x, y) => {
      const a = x * x + y - 11;
      const b = x + y * y - 7;
      return [4 * x * a + 2 * b, 2 * a + 4 * y * b];
    },
  },
};

export function resolveSurface(
  surface: string | undefined,
  expr: string | undefined,
  customRange?: { x: [number, number]; y: [number, number] }
): SurfaceDefinition {
  if (surface && surface in BUILTIN_SURFACES) {
    const base = BUILTIN_SURFACES[surface as BuiltinSurfaceName];
    if (customRange) {
      return { ...base, xRange: customRange.x, yRange: customRange.y };
    }
    return base;
  }

  const rawExpr = expr || (surface && !(surface in BUILTIN_SURFACES) ? surface : 'x^2 + y^2');
  const compiled = buildGradient2D(rawExpr);
  return {
    name: 'custom',
    formulaLabel: `f(x, y) = ${rawExpr}`,
    xRange: customRange?.x ?? [-3, 3],
    yRange: customRange?.y ?? [-3, 3],
    useLogContours: false,
    minima: [],
    f: (x, y) => safeEvalNumber(compiled.f, { x, y }),
    grad: (x, y) => {
      const gx = safeEvalNumber(compiled.dfdx, { x, y });
      const gy = safeEvalNumber(compiled.dfdy, { x, y });
      return gx !== null && gy !== null ? [gx, gy] : null;
    },
  };
}

export interface OptimizerPoint {
  step: number;
  x: number;
  y: number;
  loss: number;
}

export interface OptimizerTrajectory {
  label: string;
  type: OptimizerKind;
  color: string;
  lr: number;
  points: OptimizerPoint[];
  diverged: boolean;
}

const DEFAULT_OPTIMIZER_COLORS = ['#7B287D', '#0EA5E9', '#10B981', '#F59E0B', '#EF4444'];

export function runOptimizer(params: {
  surface: SurfaceDefinition;
  start: [number, number];
  config: OptimizerConfig;
  steps: number;
  sgdNoise?: number;
  seed?: number;
  index?: number;
}): OptimizerTrajectory {
  const { surface, start, config, steps, sgdNoise = 0, seed = 42, index = 0 } = params;
  const maxSteps = Math.max(1, Math.min(2000, Math.floor(steps)));
  const lr = Math.max(1e-6, Math.min(10, config.lr));
  const color = config.color || DEFAULT_OPTIMIZER_COLORS[index % DEFAULT_OPTIMIZER_COLORS.length];
  const label = config.label || config.type.toUpperCase();

  const rng = createSeededRng(seed + index * 37);
  const bound = Math.max(
    Math.abs(surface.xRange[0]),
    Math.abs(surface.xRange[1]),
    Math.abs(surface.yRange[0]),
    Math.abs(surface.yRange[1]),
    10
  ) * 15;

  let x = start[0];
  let y = start[1];
  const initLoss = surface.f(x, y) ?? NaN;
  const points: OptimizerPoint[] = [{ step: 0, x, y, loss: initLoss }];

  let vx = 0;
  let vy = 0;
  let mx = 0;
  let my = 0;
  let s2x = 0;
  let s2y = 0;

  const beta = config.beta ?? 0.9;
  const beta1 = config.beta1 ?? 0.9;
  const beta2 = config.beta2 ?? 0.999;
  const eps = config.eps ?? 1e-8;
  let diverged = false;

  for (let t = 1; t <= maxSteps; t += 1) {
    const g = surface.grad(x, y);
    if (!g || !Number.isFinite(g[0]) || !Number.isFinite(g[1])) {
      diverged = true;
      break;
    }

    let gx = g[0];
    let gy = g[1];
    if (sgdNoise > 0) {
      gx += sgdNoise * sampleStandardNormal(rng);
      gy += sgdNoise * sampleStandardNormal(rng);
    }

    if (config.type === 'gd') {
      x -= lr * gx;
      y -= lr * gy;
    } else if (config.type === 'momentum') {
      vx = beta * vx + gx;
      vy = beta * vy + gy;
      x -= lr * vx;
      y -= lr * vy;
    } else if (config.type === 'adam') {
      mx = beta1 * mx + (1 - beta1) * gx;
      my = beta1 * my + (1 - beta1) * gy;
      s2x = beta2 * s2x + (1 - beta2) * gx * gx;
      s2y = beta2 * s2y + (1 - beta2) * gy * gy;
      const mHatX = mx / (1 - Math.pow(beta1, t));
      const mHatY = my / (1 - Math.pow(beta1, t));
      const vHatX = s2x / (1 - Math.pow(beta2, t));
      const vHatY = s2y / (1 - Math.pow(beta2, t));
      x -= (lr * mHatX) / (Math.sqrt(vHatX) + eps);
      y -= (lr * mHatY) / (Math.sqrt(vHatY) + eps);
    }

    const loss = surface.f(x, y);
    if (
      loss === null ||
      !Number.isFinite(loss) ||
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      Math.abs(x) > bound ||
      Math.abs(y) > bound
    ) {
      diverged = true;
      break;
    }

    points.push({ step: t, x, y, loss });
  }

  return { label, type: config.type, color, lr, points, diverged };
}
