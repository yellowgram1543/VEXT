import { compile, derivative, parse, type EvalFunction, type MathNode } from 'mathjs';

/**
 * Safe mathjs expression compilation & evaluation helpers for V5 (`function-plot`)
 * and V6 (`gradient-field`). Never uses `eval` or `new Function` (Rule 0.6).
 */

export function safeCompile(expr: string): EvalFunction | null {
  try {
    return compile(expr);
  } catch {
    return null;
  }
}

export function safeEvalNumber(
  fn: EvalFunction | null,
  scope: Record<string, number>
): number | null {
  if (!fn) return null;
  try {
    const val = fn.evaluate(scope);
    return typeof val === 'number' && Number.isFinite(val) ? val : null;
  } catch {
    return null;
  }
}

export function evalScalarOrExpr(
  raw: number | string,
  scope: Record<string, number>
): number | null {
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? raw : null;
  }
  return safeEvalNumber(safeCompile(raw), scope);
}

/**
 * Precomputes symbolic derivatives f^(0), f^(1), ..., f^(maxOrder) wrt `x`
 * using mathjs `derivative`.
 */
export function buildTaylorDerivatives(expr: string, maxOrder: number): Array<EvalFunction | null> {
  const capped = Math.max(0, Math.min(10, Math.floor(maxOrder)));
  const out: Array<EvalFunction | null> = [];
  try {
    let node: MathNode = parse(expr);
    out.push(node.compile());
    for (let k = 1; k <= capped; k += 1) {
      node = derivative(node, 'x');
      out.push(node.compile());
    }
  } catch {
    return [];
  }
  return out;
}

export function evalTaylorAt(
  derivs: Array<EvalFunction | null>,
  order: number,
  center: number,
  x: number,
  paramsScope: Record<string, number>
): number | null {
  const maxK = Math.min(order, derivs.length - 1);
  if (maxK < 0) return null;
  const baseScope = { ...paramsScope, x: center };
  let sum = 0;
  let fact = 1;
  let dxPow = 1;
  const dx = x - center;
  for (let k = 0; k <= maxK; k += 1) {
    if (k > 0) {
      fact *= k;
      dxPow *= dx;
    }
    const fk = safeEvalNumber(derivs[k], baseScope);
    if (fk === null) return null;
    sum += (fk / fact) * dxPow;
  }
  return Number.isFinite(sum) ? sum : null;
}

/**
 * Computes symbolic partial derivatives ∂f/∂x and ∂f/∂y for V6 `gradient-field`.
 */
export function buildGradient2D(expr: string): {
  f: EvalFunction | null;
  dfdx: EvalFunction | null;
  dfdy: EvalFunction | null;
} {
  try {
    const node = parse(expr);
    return {
      f: node.compile(),
      dfdx: derivative(node, 'x').compile(),
      dfdy: derivative(node, 'y').compile(),
    };
  } catch {
    return { f: null, dfdx: null, dfdy: null };
  }
}

export interface EigenPair2D {
  lambda: number;
  vector: [number, number];
}

/**
 * Exact real eigenvalues and unit eigenvectors for a 2x2 real matrix.
 */
export function computeRealEigen2x2(matrix: [[number, number], [number, number]]): {
  hasReal: boolean;
  pairs: EigenPair2D[];
} {
  const [[a, b], [c, d]] = matrix;
  const trace = a + d;
  const det = a * d - b * c;
  const disc = trace * trace - 4 * det;

  if (disc < -1e-9) {
    return { hasReal: false, pairs: [] };
  }

  const sqrtDisc = Math.sqrt(Math.max(0, disc));
  const l1 = (trace + sqrtDisc) / 2;
  const l2 = (trace - sqrtDisc) / 2;

  const findUnitEigenvector = (lambda: number): [number, number] => {
    // Solve (A - lambda I) v = 0: row 1 is (a - lambda, b), row 2 is (c, d - lambda)
    const r1x = a - lambda;
    const r1y = b;
    const r2x = c;
    const r2y = d - lambda;

    let vx: number;
    let vy: number;
    if (Math.hypot(r1x, r1y) >= Math.hypot(r2x, r2y) && Math.hypot(r1x, r1y) > 1e-9) {
      vx = -r1y;
      vy = r1x;
    } else if (Math.hypot(r2x, r2y) > 1e-9) {
      vx = -r2y;
      vy = r2x;
    } else {
      // Scalar matrix lambda * I: any direction is an eigenvector
      return [1, 0];
    }
    const norm = Math.hypot(vx, vy) || 1;
    return [vx / norm, vy / norm];
  };

  if (Math.abs(l1 - l2) < 1e-7) {
    // Check if scalar multiple of identity (geometric multiplicity 2)
    if (Math.abs(b) < 1e-7 && Math.abs(c) < 1e-7 && Math.abs(a - d) < 1e-7) {
      return {
        hasReal: true,
        pairs: [
          { lambda: l1, vector: [1, 0] },
          { lambda: l1, vector: [0, 1] },
        ],
      };
    }
    return { hasReal: true, pairs: [{ lambda: l1, vector: findUnitEigenvector(l1) }] };
  }

  return {
    hasReal: true,
    pairs: [
      { lambda: l1, vector: findUnitEigenvector(l1) },
      { lambda: l2, vector: findUnitEigenvector(l2) },
    ],
  };
}
