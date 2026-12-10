/**
 * Shared 2D scalar-field contouring & constraint-projection utilities.
 * Used by V6 (`gradient-field`), V10 (`constraint-plot`), and V11 (`optimizer-race`).
 */

export type Segment2D = [number, number, number, number];

/**
 * Simple marching squares returning line segments `[x1, y1, x2, y2]` for one contour level.
 */
export function marchingSquares(
  grid: number[][],
  level: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number
): Segment2D[] {
  const ny = grid.length - 1;
  if (ny <= 0) return [];
  const nx = grid[0].length - 1;
  if (nx <= 0) return [];

  const dx = (xMax - xMin) / nx;
  const dy = (yMax - yMin) / ny;
  const segments: Segment2D[] = [];

  const interp = (a: number, b: number, va: number, vb: number) => {
    const denom = vb - va;
    if (Math.abs(denom) < 1e-12) return (a + b) / 2;
    const t = Math.max(0, Math.min(1, (level - va) / denom));
    return a + t * (b - a);
  };

  for (let j = 0; j < ny; j += 1) {
    const y0 = yMin + j * dy;
    const y1 = y0 + dy;
    for (let i = 0; i < nx; i += 1) {
      const x0 = xMin + i * dx;
      const x1 = x0 + dx;
      const v00 = grid[j][i];
      const v10 = grid[j][i + 1];
      const v11 = grid[j + 1][i + 1];
      const v01 = grid[j + 1][i];
      if (![v00, v10, v11, v01].every(Number.isFinite)) continue;

      const pts: Array<[number, number]> = [];
      if ((v00 < level) !== (v10 < level)) pts.push([interp(x0, x1, v00, v10), y0]);
      if ((v10 < level) !== (v11 < level)) pts.push([x1, interp(y0, y1, v10, v11)]);
      if ((v01 < level) !== (v11 < level)) pts.push([interp(x0, x1, v01, v11), y1]);
      if ((v00 < level) !== (v01 < level)) pts.push([x0, interp(y0, y1, v00, v01)]);

      if (pts.length === 2) {
        segments.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
      } else if (pts.length === 4) {
        segments.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
        segments.push([pts[2][0], pts[2][1], pts[3][0], pts[3][1]]);
      }
    }
  }
  return segments;
}

/**
 * Evaluates a 2D scalar function on an `(res + 1) x (res + 1)` grid.
 */
export function sampleScalarGrid(
  evalFn: (x: number, y: number) => number | null,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  res = 40
): { grid: number[][]; minV: number; maxV: number } {
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const grid: number[][] = [];
  let minV = Infinity;
  let maxV = -Infinity;

  for (let j = 0; j <= res; j += 1) {
    const y = yMin + (ySpan * j) / res;
    const row: number[] = [];
    for (let i = 0; i <= res; i += 1) {
      const x = xMin + (xSpan * i) / res;
      const v = evalFn(x, y);
      const num = v !== null && Number.isFinite(v) ? v : NaN;
      row.push(num);
      if (Number.isFinite(num)) {
        if (num < minV) minV = num;
        if (num > maxV) maxV = num;
      }
    }
    grid.push(row);
  }
  return { grid, minV, maxV };
}

/**
 * Linearly spaced contour levels strictly inside `(minV, maxV)`.
 */
export function computeLinearContourLevels(minV: number, maxV: number, count = 8): number[] {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV) || maxV - minV < 1e-9) return [];
  const levels: number[] = [];
  for (let k = 1; k <= count; k += 1) {
    levels.push(minV + (k / (count + 1)) * (maxV - minV));
  }
  return levels;
}

/**
 * Log-spaced contour levels (ideal for steep valleys like Rosenbrock or Himmelblau).
 */
export function computeLogContourLevels(minV: number, maxV: number, count = 12): number[] {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV) || maxV - minV < 1e-9) return [];
  const span = maxV - minV;
  const levels: number[] = [];
  for (let k = 1; k <= count; k += 1) {
    const t = k / (count + 1);
    // Exponential spacing concentrates contours near the minimum
    const frac = (Math.pow(10, t * 2.5) - 1) / (Math.pow(10, 2.5) - 1);
    levels.push(minV + frac * span);
  }
  return levels;
}

/**
 * Projects `(x, y)` onto the implicit curve `g(x, y) = 0` via damped Newton steps,
 * clamped to `[xRange, yRange]`.
 */
export function projectOntoZeroLevel(
  startX: number,
  startY: number,
  gEval: (x: number, y: number) => number | null,
  gxEval: (x: number, y: number) => number | null,
  gyEval: (x: number, y: number) => number | null,
  xRange: [number, number],
  yRange: [number, number],
  maxIter = 12
): { x: number; y: number; residual: number } {
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  let x = clamp(startX, xRange[0], xRange[1]);
  let y = clamp(startY, yRange[0], yRange[1]);

  for (let iter = 0; iter < maxIter; iter += 1) {
    const gv = gEval(x, y);
    const gx = gxEval(x, y);
    const gy = gyEval(x, y);
    if (gv === null || gx === null || gy === null) break;
    if (Math.abs(gv) < 1e-7) return { x, y, residual: Math.abs(gv) };
    const normSq = gx * gx + gy * gy;
    if (normSq < 1e-12) break;
    const step = gv / normSq;
    x = clamp(x - step * gx, xRange[0], xRange[1]);
    y = clamp(y - step * gy, yRange[0], yRange[1]);
  }

  const finalG = gEval(x, y);
  return { x, y, residual: finalG !== null ? Math.abs(finalG) : Infinity };
}

/**
 * Computes the cosine similarity and parallelism metric between two 2D gradients.
 * `parallelism = |cos(theta)|` in `[0, 1]`; `1` means perfectly parallel (Lagrange condition).
 */
export function gradientParallelism(
  fx: number,
  fy: number,
  gx: number,
  gy: number
): {
  parallelism: number;
  sinAngle: number;
  lambda: number | null;
  isParallel: boolean;
} {
  const fNorm = Math.hypot(fx, fy);
  const gNorm = Math.hypot(gx, gy);
  if (gNorm < 1e-9) {
    return { parallelism: 0, sinAngle: 1, lambda: null, isParallel: false };
  }
  if (fNorm < 1e-9) {
    // Stationary point of f directly on g = 0 => lambda = 0 satisfies nabla f = lambda nabla g
    return { parallelism: 1, sinAngle: 0, lambda: 0, isParallel: true };
  }
  const dot = fx * gx + fy * gy;
  const cross = Math.abs(fx * gy - fy * gx);
  const cosAbs = Math.min(1, Math.abs(dot) / (fNorm * gNorm));
  const sinAngle = Math.min(1, cross / (fNorm * gNorm));
  const lambda = dot / (gNorm * gNorm);
  // Within ~3.5 degrees of parallel
  const isParallel = sinAngle < 0.06;
  return { parallelism: cosAbs, sinAngle, lambda, isParallel };
}
