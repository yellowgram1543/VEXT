/**
 * Pure deterministic Classical ML algorithms for Tier 4 visualizers:
 * - V12 `scatter-fit`: OLS linear regression & MSE
 * - V13 `fit-lab`: polynomial regression with Ridge regularization (normal equations in normalized coords)
 * - V14 `threshold-slider`: score generator, confusion matrix, precision/recall/F1, ROC & AUC
 * - V15 `boundary-painter`: 2D datasets + fast TS classifiers (Logistic, kNN, RBF-SVM, CART Tree)
 */

import { createSeededRng, sampleStandardNormal } from '@/lib/probability-lab';
import { safeCompile, safeEvalNumber } from '@/lib/safe-math';

// ---------------------------------------------------------------------------
// V12: Scatter Fit (Ordinary Least Squares)
// ---------------------------------------------------------------------------

export interface LinearFitResult {
  w: number;
  b: number;
  mse: number;
  r2: number;
}

export function computeLinearMSE(points: Array<[number, number]>, w: number, b: number): number {
  if (points.length === 0) return 0;
  let sumSq = 0;
  for (const [x, y] of points) {
    const r = y - (w * x + b);
    sumSq += r * r;
  }
  return sumSq / points.length;
}

export function fitLinearOLS(points: Array<[number, number]>): LinearFitResult {
  const n = points.length;
  if (n === 0) return { w: 0, b: 0, mse: 0, r2: 0 };
  if (n === 1) return { w: 0, b: points[0][1], mse: 0, r2: 1 };

  let meanX = 0;
  let meanY = 0;
  for (const [x, y] of points) {
    meanX += x;
    meanY += y;
  }
  meanX /= n;
  meanY /= n;

  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (const [x, y] of points) {
    const dx = x - meanX;
    const dy = y - meanY;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }

  const w = sxx > 1e-12 ? sxy / sxx : 0;
  const b = meanY - w * meanX;
  const mse = computeLinearMSE(points, w, b);
  const ssRes = mse * n;
  const r2 = syy > 1e-12 ? Math.max(0, 1 - ssRes / syy) : 1;

  return { w, b, mse, r2 };
}

// ---------------------------------------------------------------------------
// V13: Fit Lab (Polynomial + Ridge Regression)
// ---------------------------------------------------------------------------

export interface PolynomialFit {
  degree: number;
  lambda: number;
  xCenter: number;
  xHalfSpan: number;
  coeffs: number[]; // coeffs[k] multiplies u^k where u = (x - xCenter) / xHalfSpan
}

/** Solves A x = b via Gaussian elimination with partial pivoting. */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col += 1) {
    // Partial pivot
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r += 1) {
      const a = Math.abs(M[r][col]);
      if (a > maxAbs) {
        maxAbs = a;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) {
      M[col][col] = 1e-12;
    }
    const denom = M[col][col];
    for (let r = col + 1; r < n; r += 1) {
      const factor = M[r][col] / denom;
      for (let c = col; c <= n; c += 1) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j += 1) {
      sum -= M[i][j] * x[j];
    }
    x[i] = Math.abs(M[i][i]) > 1e-12 ? sum / M[i][i] : 0;
  }
  return x;
}

export function generateRegressionData(params: {
  trueFunction: string;
  noise: number;
  n: number;
  seed: number;
  xMin?: number;
  xMax?: number;
}): {
  train: Array<[number, number]>;
  val: Array<[number, number]>;
  xMin: number;
  xMax: number;
  evalTrue: (x: number) => number;
} {
  const { trueFunction, noise, n, seed, xMin = -1.5, xMax = 1.5 } = params;
  const compiled = safeCompile(trueFunction);
  const evalTrue = (x: number) => safeEvalNumber(compiled, { x }) ?? 0;

  const rng = createSeededRng(seed);
  const nTrain = Math.max(4, Math.min(200, Math.round(n)));
  const nVal = Math.max(24, Math.min(100, nTrain * 2));

  const train: Array<[number, number]> = [];
  for (let i = 0; i < nTrain; i += 1) {
    // Stratified jittered x so the domain is well-covered even at small n
    const base = (i + 0.15 + 0.7 * rng()) / nTrain;
    const x = xMin + base * (xMax - xMin);
    const y = evalTrue(x) + noise * sampleStandardNormal(rng);
    train.push([x, y]);
  }

  const val: Array<[number, number]> = [];
  for (let i = 0; i < nVal; i += 1) {
    const x = xMin + rng() * (xMax - xMin);
    const y = evalTrue(x) + noise * sampleStandardNormal(rng);
    val.push([x, y]);
  }

  return { train, val, xMin, xMax, evalTrue };
}

export function fitPolynomialRidge(
  points: Array<[number, number]>,
  degree: number,
  lambda = 0,
  xMin = -1.5,
  xMax = 1.5
): PolynomialFit {
  const deg = Math.max(0, Math.min(18, Math.round(degree)));
  const m = deg + 1;
  const xCenter = (xMin + xMax) / 2;
  const xHalfSpan = (xMax - xMin) / 2 || 1;

  // Build normal equations: (X^T X + lambda * I_no_bias + tiny jitter) w = X^T y
  const XtX: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  const Xty: number[] = new Array<number>(m).fill(0);

  for (const [x, y] of points) {
    const u = (x - xCenter) / xHalfSpan;
    const powers = new Array<number>(m);
    powers[0] = 1;
    for (let k = 1; k < m; k += 1) {
      powers[k] = powers[k - 1] * u;
    }
    for (let r = 0; r < m; r += 1) {
      Xty[r] += powers[r] * y;
      for (let c = 0; c < m; c += 1) {
        XtX[r][c] += powers[r] * powers[c];
      }
    }
  }

  const effectiveLambda = Math.max(0, lambda);
  for (let i = 0; i < m; i += 1) {
    // Tiny numerical ridge on diagonal prevents singular matrix when degree >= n
    XtX[i][i] += (i === 0 ? 1e-10 : effectiveLambda + 1e-10);
  }

  const coeffs = solveLinearSystem(XtX, Xty);
  return { degree: deg, lambda: effectiveLambda, xCenter, xHalfSpan, coeffs };
}

export function evalPolynomial(fit: PolynomialFit, x: number): number {
  const u = (x - fit.xCenter) / fit.xHalfSpan;
  let val = 0;
  let pow = 1;
  for (let k = 0; k < fit.coeffs.length; k += 1) {
    val += fit.coeffs[k] * pow;
    pow *= u;
  }
  return val;
}

export function computePolynomialMSE(
  fit: PolynomialFit,
  points: Array<[number, number]>
): number {
  if (points.length === 0) return 0;
  let sumSq = 0;
  for (const [x, y] of points) {
    const r = y - evalPolynomial(fit, x);
    sumSq += r * r;
  }
  return sumSq / points.length;
}

// ---------------------------------------------------------------------------
// V14: Threshold Slider (Confusion Matrix, Metrics, ROC & AUC)
// ---------------------------------------------------------------------------

export function generateBinaryScores(params: {
  nPos: number;
  nNeg: number;
  separation: number;
  seed: number;
}): { positive: number[]; negative: number[] } {
  const { nPos, nNeg, separation, seed } = params;
  const rng = createSeededRng(seed);
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
  const halfSep = separation / 2;

  const positive: number[] = [];
  for (let i = 0; i < Math.max(1, Math.min(2000, Math.round(nPos))); i += 1) {
    positive.push(sigmoid(halfSep + sampleStandardNormal(rng)));
  }

  const negative: number[] = [];
  for (let i = 0; i < Math.max(1, Math.min(2000, Math.round(nNeg))); i += 1) {
    negative.push(sigmoid(-halfSep + sampleStandardNormal(rng)));
  }

  return { positive, negative };
}

export interface ConfusionMetrics {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
  tpr: number;
  fpr: number;
}

export function computeConfusionMetrics(
  positive: number[],
  negative: number[],
  threshold: number
): ConfusionMetrics {
  let tp = 0;
  let fn = 0;
  for (const s of positive) {
    if (s >= threshold) tp += 1;
    else fn += 1;
  }

  let fp = 0;
  let tn = 0;
  for (const s of negative) {
    if (s >= threshold) fp += 1;
    else tn += 1;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const total = tp + fp + tn + fn;
  const accuracy = total > 0 ? (tp + tn) / total : 0;
  const tpr = recall;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;

  return { tp, fp, tn, fn, precision, recall, f1, accuracy, tpr, fpr };
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export function computeROCCurve(
  positive: number[],
  negative: number[]
): { points: RocPoint[]; auc: number } {
  const nPos = positive.length;
  const nNeg = negative.length;
  if (nPos === 0 || nNeg === 0) {
    return {
      points: [
        { fpr: 0, tpr: 0, threshold: 1 },
        { fpr: 1, tpr: 1, threshold: 0 },
      ],
      auc: 0.5,
    };
  }

  const all: Array<{ score: number; isPos: boolean }> = [
    ...positive.map((score) => ({ score, isPos: true })),
    ...negative.map((score) => ({ score, isPos: false })),
  ].sort((a, b) => b.score - a.score);

  const points: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1.001 }];
  let tp = 0;
  let fp = 0;

  let i = 0;
  while (i < all.length) {
    const score = all[i].score;
    while (i < all.length && all[i].score === score) {
      if (all[i].isPos) tp += 1;
      else fp += 1;
      i += 1;
    }
    points.push({ fpr: fp / nNeg, tpr: tp / nPos, threshold: score });
  }

  if (points[points.length - 1].fpr < 1 || points[points.length - 1].tpr < 1) {
    points.push({ fpr: 1, tpr: 1, threshold: -0.001 });
  }

  // Trapezoidal integration for exact AUC
  let auc = 0;
  for (let j = 1; j < points.length; j += 1) {
    const dx = points[j].fpr - points[j - 1].fpr;
    const avgY = (points[j].tpr + points[j - 1].tpr) / 2;
    auc += dx * avgY;
  }

  return { points, auc: Math.max(0, Math.min(1, auc)) };
}

// ---------------------------------------------------------------------------
// V15: Boundary Painter (2D Datasets + Fast In-Browser Classifiers)
// ---------------------------------------------------------------------------

export type Dataset2DKind = 'blobs' | 'moons' | 'circles' | 'xor' | 'custom';
export type ClassifierKind = 'logistic' | 'knn' | 'svm-rbf' | 'tree';

export interface LabeledPoint2D {
  x: number;
  y: number;
  label: 0 | 1;
}

export function generate2DDataset(
  kind: Exclude<Dataset2DKind, 'custom'>,
  n = 120,
  seed = 1
): LabeledPoint2D[] {
  const rng = createSeededRng(seed);
  const half = Math.max(4, Math.floor(n / 2));
  const pts: LabeledPoint2D[] = [];

  if (kind === 'blobs') {
    for (let i = 0; i < half; i += 1) {
      pts.push({
        x: -1.0 + 0.55 * sampleStandardNormal(rng),
        y: -0.7 + 0.55 * sampleStandardNormal(rng),
        label: 0,
      });
      pts.push({
        x: 1.0 + 0.55 * sampleStandardNormal(rng),
        y: 0.7 + 0.55 * sampleStandardNormal(rng),
        label: 1,
      });
    }
  } else if (kind === 'moons') {
    for (let i = 0; i < half; i += 1) {
      const a0 = (Math.PI * i) / Math.max(1, half - 1);
      pts.push({
        x: Math.cos(a0) * 1.2 - 0.5 + 0.16 * sampleStandardNormal(rng),
        y: Math.sin(a0) * 1.2 - 0.2 + 0.16 * sampleStandardNormal(rng),
        label: 0,
      });
      const a1 = (Math.PI * i) / Math.max(1, half - 1);
      pts.push({
        x: 1.2 - Math.cos(a1) * 1.2 - 0.5 + 0.16 * sampleStandardNormal(rng),
        y: 0.5 - Math.sin(a1) * 1.2 - 0.2 + 0.16 * sampleStandardNormal(rng),
        label: 1,
      });
    }
  } else if (kind === 'circles') {
    for (let i = 0; i < half; i += 1) {
      const th0 = rng() * 2 * Math.PI;
      const r0 = 0.65 + 0.15 * sampleStandardNormal(rng);
      pts.push({ x: r0 * Math.cos(th0), y: r0 * Math.sin(th0), label: 0 });

      const th1 = rng() * 2 * Math.PI;
      const r1 = 1.75 + 0.18 * sampleStandardNormal(rng);
      pts.push({ x: r1 * Math.cos(th1), y: r1 * Math.sin(th1), label: 1 });
    }
  } else if (kind === 'xor') {
    const q = Math.max(2, Math.floor(half / 2));
    const centers: Array<[number, number, 0 | 1]> = [
      [-1.1, -1.1, 0],
      [1.1, 1.1, 0],
      [-1.1, 1.1, 1],
      [1.1, -1.1, 1],
    ];
    for (const [cx, cy, label] of centers) {
      for (let i = 0; i < q; i += 1) {
        pts.push({
          x: cx + 0.45 * sampleStandardNormal(rng),
          y: cy + 0.45 * sampleStandardNormal(rng),
          label,
        });
      }
    }
  }

  return pts;
}

export interface ClassifierParams {
  k?: number;
  C?: number;
  gamma?: number;
  maxDepth?: number;
}

export interface TrainedClassifier {
  predictProb: (x: number, y: number) => number;
  predict: (x: number, y: number) => 0 | 1;
  trainAccuracy: number;
}

interface CartNode {
  leaf: boolean;
  prob1: number;
  axis?: 0 | 1;
  threshold?: number;
  left?: CartNode;
  right?: CartNode;
}

function buildCartTree(points: LabeledPoint2D[], depth: number, maxDepth: number): CartNode {
  const n = points.length;
  if (n === 0) return { leaf: true, prob1: 0.5 };
  let count1 = 0;
  for (const p of points) if (p.label === 1) count1 += 1;
  const prob1 = count1 / n;

  if (depth >= maxDepth || count1 === 0 || count1 === n || n < 4) {
    return { leaf: true, prob1 };
  }

  let bestGini = Infinity;
  let bestAxis: 0 | 1 = 0;
  let bestThreshold = 0;
  let bestLeft: LabeledPoint2D[] = [];
  let bestRight: LabeledPoint2D[] = [];

  for (const axis of [0, 1] as const) {
    const sorted = [...points].sort((a, b) => (axis === 0 ? a.x - b.x : a.y - b.y));
    let left1 = 0;
    for (let i = 0; i < n - 1; i += 1) {
      if (sorted[i].label === 1) left1 += 1;
      const v0 = axis === 0 ? sorted[i].x : sorted[i].y;
      const v1 = axis === 0 ? sorted[i + 1].x : sorted[i + 1].y;
      if (Math.abs(v1 - v0) < 1e-9) continue;

      const leftN = i + 1;
      const rightN = n - leftN;
      const right1 = count1 - left1;
      const pL = left1 / leftN;
      const pR = right1 / rightN;
      const gini =
        (leftN / n) * (1 - pL * pL - (1 - pL) * (1 - pL)) +
        (rightN / n) * (1 - pR * pR - (1 - pR) * (1 - pR));

      if (gini < bestGini) {
        bestGini = gini;
        bestAxis = axis;
        bestThreshold = (v0 + v1) / 2;
        bestLeft = sorted.slice(0, leftN);
        bestRight = sorted.slice(leftN);
      }
    }
  }

  if (bestLeft.length === 0 || bestRight.length === 0) {
    return { leaf: true, prob1 };
  }

  return {
    leaf: false,
    prob1,
    axis: bestAxis,
    threshold: bestThreshold,
    left: buildCartTree(bestLeft, depth + 1, maxDepth),
    right: buildCartTree(bestRight, depth + 1, maxDepth),
  };
}

function evalCartTree(node: CartNode, x: number, y: number): number {
  let cur = node;
  while (!cur.leaf) {
    const val = cur.axis === 0 ? x : y;
    cur = val <= (cur.threshold ?? 0) ? cur.left! : cur.right!;
  }
  return cur.prob1;
}

export function trainClassifier(
  model: ClassifierKind,
  points: LabeledPoint2D[],
  params: ClassifierParams = {}
): TrainedClassifier {
  if (points.length === 0) {
    return {
      predictProb: () => 0.5,
      predict: () => 0,
      trainAccuracy: 0,
    };
  }

  const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  let predictProb: (x: number, y: number) => number;

  if (model === 'logistic') {
    const reg = 0.01;
    let w1 = 0;
    let w2 = 0;
    let b = 0;
    let vw1 = 0;
    let vw2 = 0;
    let vb = 0;
    const lr = 0.25;
    const n = points.length;

    for (let iter = 0; iter < 160; iter += 1) {
      let g1 = 0;
      let g2 = 0;
      let gb = 0;
      for (const p of points) {
        const pred = sigmoid(w1 * p.x + w2 * p.y + b);
        const diff = pred - p.label;
        g1 += diff * p.x;
        g2 += diff * p.y;
        gb += diff;
      }
      g1 = g1 / n + reg * w1;
      g2 = g2 / n + reg * w2;
      gb = gb / n;

      vw1 = 0.85 * vw1 + g1;
      vw2 = 0.85 * vw2 + g2;
      vb = 0.85 * vb + gb;
      w1 -= lr * vw1;
      w2 -= lr * vw2;
      b -= lr * vb;
    }

    predictProb = (x, y) => sigmoid(w1 * x + w2 * y + b);
  } else if (model === 'knn') {
    const k = Math.max(1, Math.min(points.length, Math.round(params.k ?? 5)));
    predictProb = (x, y) => {
      const dists = points.map((p) => ({
        d: (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y),
        label: p.label,
      }));
      dists.sort((a, b) => a.d - b.d);
      let votes = 0;
      for (let i = 0; i < k; i += 1) votes += dists[i].label;
      return votes / k;
    };
  } else if (model === 'svm-rbf') {
    // Fast dual RBF-SVM coordinate ascent with L2-hinge / soft margin C (runs <15ms for <=250 pts)
    const C = Math.max(0.05, Math.min(100, params.C ?? 1));
    const gamma = Math.max(0.05, Math.min(20, params.gamma ?? 1));
    const sub = points.length > 220 ? points.slice(0, 220) : points;
    const n = sub.length;
    const ys = sub.map((p) => (p.label === 1 ? 1 : -1));

    // Precompute RBF Gram matrix K
    const K: Float64Array[] = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i += 1) {
      K[i][i] = 1;
      for (let j = i + 1; j < n; j += 1) {
        const dx = sub[i].x - sub[j].x;
        const dy = sub[i].y - sub[j].y;
        const kval = Math.exp(-gamma * (dx * dx + dy * dy));
        K[i][j] = kval;
        K[j][i] = kval;
      }
    }

    const alpha = new Float64Array(n);
    let bias = 0;
    const fCache = new Float64Array(n);

    // Simplified SMO-style pair updates (deterministic order)
    const passes = 14;
    for (let pass = 0; pass < passes; pass += 1) {
      let changed = 0;
      for (let i = 0; i < n; i += 1) {
        const Ei = fCache[i] + bias - ys[i];
        if ((ys[i] * Ei < -1e-3 && alpha[i] < C) || (ys[i] * Ei > 1e-3 && alpha[i] > 0)) {
          // Pick partner j maximizing |Ei - Ej|
          let j = (i + 1 + pass) % n;
          let maxDiff = -1;
          for (let cand = 0; cand < n; cand += 1) {
            if (cand === i) continue;
            const d = Math.abs(Ei - (fCache[cand] + bias - ys[cand]));
            if (d > maxDiff) {
              maxDiff = d;
              j = cand;
            }
          }

          const Ej = fCache[j] + bias - ys[j];
          const aiOld = alpha[i];
          const ajOld = alpha[j];
          let L: number;
          let H: number;
          if (ys[i] !== ys[j]) {
            L = Math.max(0, ajOld - aiOld);
            H = Math.min(C, C + ajOld - aiOld);
          } else {
            L = Math.max(0, aiOld + ajOld - C);
            H = Math.min(C, aiOld + ajOld);
          }
          if (L >= H) continue;

          const eta = 2 * K[i][j] - K[i][i] - K[j][j];
          if (eta >= -1e-9) continue;

          let ajNew = ajOld - (ys[j] * (Ei - Ej)) / eta;
          ajNew = Math.max(L, Math.min(H, ajNew));
          if (Math.abs(ajNew - ajOld) < 1e-5) continue;

          const aiNew = aiOld + ys[i] * ys[j] * (ajOld - ajNew);
          const dAi = (aiNew - aiOld) * ys[i];
          const dAj = (ajNew - ajOld) * ys[j];

          const b1 = bias - Ei - dAi * K[i][i] - dAj * K[i][j];
          const b2 = bias - Ej - dAi * K[i][j] - dAj * K[j][j];
          if (aiNew > 0 && aiNew < C) bias = b1;
          else if (ajNew > 0 && ajNew < C) bias = b2;
          else bias = (b1 + b2) / 2;

          alpha[i] = aiNew;
          alpha[j] = ajNew;

          for (let t = 0; t < n; t += 1) {
            fCache[t] += dAi * K[i][t] + dAj * K[j][t];
          }
          changed += 1;
        }
      }
      if (changed === 0) break;
    }

    // Collect non-zero support vectors for fast grid evaluation
    const svs: Array<{ x: number; y: number; coeff: number }> = [];
    for (let i = 0; i < n; i += 1) {
      if (alpha[i] > 1e-5) {
        svs.push({ x: sub[i].x, y: sub[i].y, coeff: alpha[i] * ys[i] });
      }
    }

    predictProb = (x, y) => {
      let score = bias;
      for (const sv of svs) {
        const dx = sv.x - x;
        const dy = sv.y - y;
        score += sv.coeff * Math.exp(-gamma * (dx * dx + dy * dy));
      }
      return sigmoid(score * 2);
    };
  } else {
    const maxDepth = Math.max(1, Math.min(8, Math.round(params.maxDepth ?? 3)));
    const tree = buildCartTree(points, 0, maxDepth);
    predictProb = (x, y) => evalCartTree(tree, x, y);
  }

  const predict = (x: number, y: number): 0 | 1 => (predictProb(x, y) >= 0.5 ? 1 : 0);

  let correct = 0;
  for (const p of points) {
    if (predict(p.x, p.y) === p.label) correct += 1;
  }
  const trainAccuracy = correct / points.length;

  return { predictProb, predict, trainAccuracy };
}
