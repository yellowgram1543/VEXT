import { fraction, add, multiply, type Fraction } from 'mathjs';

/**
 * Pure exact-rational Gaussian elimination engine for V2 `row-reduction`.
 * Uses mathjs Fraction so every entry displays as an exact integer or fraction.
 */

export type RowOp =
  | { op: 'scale'; row: number; factor: string | number }
  | { op: 'add'; target: number; source: number; factor: string | number }
  | { op: 'swap'; a: number; b: number };

export type FractionMatrix = Fraction[][];

export function toFraction(val: string | number | Fraction): Fraction {
  if (typeof val === 'object' && val !== null && 'n' in val && 'd' in val && 's' in val) {
    return val as Fraction;
  }
  const str = typeof val === 'number' ? String(val) : val.trim();
  return fraction(str);
}

export function isZeroFraction(f: Fraction): boolean {
  return Number(f.n) === 0;
}

export function isOneFraction(f: Fraction): boolean {
  return Number(f.s) === 1 && Number(f.n) === 1 && Number(f.d) === 1;
}

export function formatFraction(f: Fraction): string {
  const n = Number(f.n);
  const d = Number(f.d);
  const s = Number(f.s);
  if (n === 0) return '0';
  const sign = s < 0 ? '-' : '';
  if (d === 1) return `${sign}${n}`;
  return `${sign}${n}/${d}`;
}

export function toFractionMatrix(raw: Array<Array<number | string>>): FractionMatrix {
  return raw.map((row) => row.map((cell) => toFraction(cell)));
}

export function applyRowOp(matrix: FractionMatrix, op: RowOp): FractionMatrix {
  const copy = matrix.map((row) => [...row]);
  const numRows = copy.length;

  if (op.op === 'swap') {
    if (op.a >= 0 && op.a < numRows && op.b >= 0 && op.b < numRows) {
      [copy[op.a], copy[op.b]] = [copy[op.b], copy[op.a]];
    }
    return copy;
  }

  if (op.op === 'scale') {
    if (op.row >= 0 && op.row < numRows) {
      const k = toFraction(op.factor);
      if (!isZeroFraction(k)) {
        copy[op.row] = copy[op.row].map((cell) => multiply(cell, k) as Fraction);
      }
    }
    return copy;
  }

  if (op.op === 'add') {
    if (
      op.target >= 0 &&
      op.target < numRows &&
      op.source >= 0 &&
      op.source < numRows &&
      op.target !== op.source
    ) {
      const k = toFraction(op.factor);
      copy[op.target] = copy[op.target].map(
        (cell, col) => add(cell, multiply(copy[op.source][col], k) as Fraction) as Fraction
      );
    }
    return copy;
  }

  return copy;
}

export function formatRowOpLatex(op: RowOp): string {
  if (op.op === 'swap') {
    return `$R_${op.a + 1} \\leftrightarrow R_${op.b + 1}$`;
  }
  if (op.op === 'scale') {
    const f = formatFraction(toFraction(op.factor));
    return `$R_${op.row + 1} \\leftarrow (${f}) R_${op.row + 1}$`;
  }
  const f = toFraction(op.factor);
  const absStr = formatFraction(fraction(Number(f.n), Number(f.d)));
  const sign = Number(f.s) < 0 ? '-' : '+';
  return `$R_${op.target + 1} \\leftarrow R_${op.target + 1} ${sign} ${absStr} R_${op.source + 1}$`;
}

export interface EchelonInfo {
  pivots: Array<{ row: number; col: number }>;
  isREF: boolean;
  isRREF: boolean;
}

export function analyzeEchelon(matrix: FractionMatrix, augmented = false): EchelonInfo {
  const numRows = matrix.length;
  const numCols = numRows > 0 ? matrix[0].length : 0;
  const coeffCols = augmented && numCols > 1 ? numCols - 1 : numCols;

  const pivots: Array<{ row: number; col: number }> = [];
  let lastPivotCol = -1;
  let seenZeroRow = false;
  let isREF = true;

  for (let r = 0; r < numRows; r += 1) {
    let pivotCol = -1;
    for (let c = 0; c < coeffCols; c += 1) {
      if (!isZeroFraction(matrix[r][c])) {
        pivotCol = c;
        break;
      }
    }

    if (pivotCol === -1) {
      seenZeroRow = true;
    } else {
      if (seenZeroRow || pivotCol <= lastPivotCol) {
        isREF = false;
      }
      lastPivotCol = pivotCol;
      pivots.push({ row: r, col: pivotCol });
    }
  }

  let isRREF = isREF;
  if (isRREF) {
    for (const { row, col } of pivots) {
      if (!isOneFraction(matrix[row][col])) {
        isRREF = false;
        break;
      }
      for (let r = 0; r < numRows; r += 1) {
        if (r !== row && !isZeroFraction(matrix[r][col])) {
          isRREF = false;
          break;
        }
      }
      if (!isRREF) break;
    }
  }

  return { pivots, isREF, isRREF };
}
