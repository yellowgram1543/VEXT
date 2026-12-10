/**
 * Pure deterministic Deep Learning engines for Tier 5 visualizers:
 * - V18 `nn-playground`: small plain-array MLP with backprop, neuron heat-maps, train/test loss
 * - V19 `conv-stepper`: 2D discrete convolution with stride, padding, presets & element-wise products
 * - V20 `unroll-viewer`: RNN / LSTM / GRU unrolling & vanishing/clipped gradient norms
 * - V21 `attention-viewer`: row-sum validation & causal masking
 * - V22 `tensor-shape`: tensor shape metrics & proportional 3D/2D/1D box geometry
 */

import { createSeededRng, sampleStandardNormal } from '@/lib/probability-lab';
import { type LabeledPoint2D } from '@/lib/classical-ml';

// ---------------------------------------------------------------------------
// V18: NN Playground (Tiny MLP in plain arrays)
// ---------------------------------------------------------------------------

export type ActivationKind = 'tanh' | 'relu' | 'sigmoid';

export interface MlpLayer {
  inDim: number;
  outDim: number;
  /** Row-major weights: weights[out * inDim + in] */
  weights: number[];
  biases: number[];
}

export interface MlpNetwork {
  activation: ActivationKind;
  layers: MlpLayer[];
}

function act(z: number, kind: ActivationKind): number {
  if (kind === 'relu') return z > 0 ? z : 0;
  if (kind === 'sigmoid') return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return Math.tanh(z);
}

function actDerivFromOutput(a: number, z: number, kind: ActivationKind): number {
  if (kind === 'relu') return z > 0 ? 1 : 0;
  if (kind === 'sigmoid') return a * (1 - a);
  return 1 - a * a;
}

export function createMlp(
  hiddenLayers: number[],
  activation: ActivationKind,
  seed = 0
): MlpNetwork {
  const rng = createSeededRng(seed + 17);
  const dims = [2, ...hiddenLayers.map((h) => Math.max(1, Math.min(8, Math.round(h)))), 1];
  const layers: MlpLayer[] = [];

  for (let l = 0; l < dims.length - 1; l += 1) {
    const inDim = dims[l];
    const outDim = dims[l + 1];
    const scale =
      activation === 'relu' && l < dims.length - 2
        ? Math.sqrt(2 / inDim)
        : Math.sqrt(1 / inDim);
    const weights = new Array<number>(outDim * inDim);
    for (let i = 0; i < weights.length; i += 1) {
      weights[i] = sampleStandardNormal(rng) * scale;
    }
    const biases = new Array<number>(outDim).fill(0);
    layers.push({ inDim, outDim, weights, biases });
  }

  return { activation, layers };
}

export function cloneMlp(net: MlpNetwork): MlpNetwork {
  return {
    activation: net.activation,
    layers: net.layers.map((l) => ({
      inDim: l.inDim,
      outDim: l.outDim,
      weights: [...l.weights],
      biases: [...l.biases],
    })),
  };
}

export function forwardMlp(
  net: MlpNetwork,
  x: number,
  y: number
): { activations: number[][]; preActs: number[][]; prob: number } {
  const activations: number[][] = [[x, y]];
  const preActs: number[][] = [[x, y]];

  let cur = [x, y];
  for (let l = 0; l < net.layers.length; l += 1) {
    const layer = net.layers[l];
    const isOut = l === net.layers.length - 1;
    const zs = new Array<number>(layer.outDim);
    const as = new Array<number>(layer.outDim);
    for (let o = 0; o < layer.outDim; o += 1) {
      let sum = layer.biases[o];
      const rowOff = o * layer.inDim;
      for (let i = 0; i < layer.inDim; i += 1) {
        sum += layer.weights[rowOff + i] * cur[i];
      }
      zs[o] = sum;
      as[o] = isOut
        ? 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, sum))))
        : act(sum, net.activation);
    }
    preActs.push(zs);
    activations.push(as);
    cur = as;
  }

  return { activations, preActs, prob: cur[0] ?? 0.5 };
}

export function evaluateMlpDataset(
  net: MlpNetwork,
  points: LabeledPoint2D[]
): { loss: number; accuracy: number } {
  if (points.length === 0) return { loss: 0, accuracy: 0 };
  let lossSum = 0;
  let correct = 0;
  for (const pt of points) {
    const p = Math.max(1e-7, Math.min(1 - 1e-7, forwardMlp(net, pt.x, pt.y).prob));
    lossSum += -(pt.label * Math.log(p) + (1 - pt.label) * Math.log(1 - p));
    if ((p >= 0.5 ? 1 : 0) === pt.label) correct += 1;
  }
  return { loss: lossSum / points.length, accuracy: correct / points.length };
}

/**
 * Performs `epochs` full-batch gradient descent steps with small L2 regularization
 * on a cloned copy of `net`, returning the updated network and loss metrics.
 */
export function trainMlpSteps(
  net: MlpNetwork,
  trainPoints: LabeledPoint2D[],
  testPoints: LabeledPoint2D[],
  lr: number,
  epochs = 1
): {
  network: MlpNetwork;
  history: Array<{ trainLoss: number; testLoss: number; trainAcc: number; testAcc: number }>;
} {
  const next = cloneMlp(net);
  const n = trainPoints.length;
  const history: Array<{ trainLoss: number; testLoss: number; trainAcc: number; testAcc: number }> =
    [];
  if (n === 0) return { network: next, history };

  const weightDecay = 0.0005;
  const numLayers = next.layers.length;

  for (let ep = 0; ep < epochs; ep += 1) {
    const gradW = next.layers.map((l) => new Float64Array(l.weights.length));
    const gradB = next.layers.map((l) => new Float64Array(l.biases.length));

    for (const pt of trainPoints) {
      const { activations, preActs, prob } = forwardMlp(next, pt.x, pt.y);

      // Output layer delta for BCE + sigmoid is simply (prob - y)
      let delta = [prob - pt.label];

      for (let l = numLayers - 1; l >= 0; l -= 1) {
        const layer = next.layers[l];
        const prevAct = activations[l];
        for (let o = 0; o < layer.outDim; o += 1) {
          const d = delta[o];
          gradB[l][o] += d;
          const rowOff = o * layer.inDim;
          for (let i = 0; i < layer.inDim; i += 1) {
            gradW[l][rowOff + i] += d * prevAct[i];
          }
        }

        if (l > 0) {
          const nextDelta = new Array<number>(layer.inDim).fill(0);
          for (let i = 0; i < layer.inDim; i += 1) {
            let sum = 0;
            for (let o = 0; o < layer.outDim; o += 1) {
              sum += layer.weights[o * layer.inDim + i] * delta[o];
            }
            nextDelta[i] =
              sum * actDerivFromOutput(activations[l][i], preActs[l][i], next.activation);
          }
          delta = nextDelta;
        }
      }
    }

    // Apply updates
    for (let l = 0; l < numLayers; l += 1) {
      const layer = next.layers[l];
      for (let i = 0; i < layer.weights.length; i += 1) {
        layer.weights[i] -= lr * (gradW[l][i] / n + weightDecay * layer.weights[i]);
      }
      for (let o = 0; o < layer.biases.length; o += 1) {
        layer.biases[o] -= lr * (gradB[l][o] / n);
      }
    }

    const tr = evaluateMlpDataset(next, trainPoints);
    const te = evaluateMlpDataset(next, testPoints);
    history.push({
      trainLoss: tr.loss,
      testLoss: te.loss,
      trainAcc: tr.accuracy,
      testAcc: te.accuracy,
    });
  }

  return { network: next, history };
}

// ---------------------------------------------------------------------------
// V19: Conv Stepper (2D Convolution)
// ---------------------------------------------------------------------------

export type ConvPresetName = 'edge-vertical' | 'edge-horizontal' | 'blur' | 'sharpen';

export const CONV_PRESETS: Record<ConvPresetName, { label: string; kernel: number[][] }> = {
  'edge-vertical': {
    label: 'Vertical Edge',
    kernel: [
      [1, 0, -1],
      [1, 0, -1],
      [1, 0, -1],
    ],
  },
  'edge-horizontal': {
    label: 'Horizontal Edge',
    kernel: [
      [1, 1, 1],
      [0, 0, 0],
      [-1, -1, -1],
    ],
  },
  blur: {
    label: 'Box Blur',
    kernel: [
      [0.11, 0.11, 0.11],
      [0.11, 0.11, 0.11],
      [0.11, 0.11, 0.11],
    ],
  },
  sharpen: {
    label: 'Sharpen',
    kernel: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
  },
};

export function computeConvOutputSize(
  n: number,
  k: number,
  padding: number,
  stride: number
): number {
  if (stride <= 0 || k <= 0) return 0;
  return Math.max(0, Math.floor((n + 2 * padding - k) / stride) + 1);
}

export function padMatrix2D(input: number[][], padding: number): number[][] {
  const p = Math.max(0, Math.round(padding));
  if (p === 0) return input.map((row) => [...row]);
  const rows = input.length;
  const cols = input[0]?.length ?? 0;
  const outRows = rows + 2 * p;
  const outCols = cols + 2 * p;
  const padded = Array.from({ length: outRows }, () => new Array<number>(outCols).fill(0));
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      padded[r + p][c + p] = input[r][c];
    }
  }
  return padded;
}

export interface ConvStep {
  outR: number;
  outC: number;
  inR0: number;
  inC0: number;
  patch: number[][];
  products: number[][];
  sum: number;
}

export function computeConv2D(
  input: number[][],
  kernel: number[][],
  stride = 1,
  padding = 0
): {
  padded: number[][];
  outRows: number;
  outCols: number;
  output: number[][];
  steps: ConvStep[];
} {
  const s = Math.max(1, Math.round(stride));
  const p = Math.max(0, Math.round(padding));
  const padded = padMatrix2D(input, p);
  const kRows = kernel.length;
  const kCols = kernel[0]?.length ?? 0;
  const outRows = computeConvOutputSize(input.length, kRows, p, s);
  const outCols = computeConvOutputSize(input[0]?.length ?? 0, kCols, p, s);

  const output = Array.from({ length: outRows }, () => new Array<number>(outCols).fill(0));
  const steps: ConvStep[] = [];

  for (let outR = 0; outR < outRows; outR += 1) {
    for (let outC = 0; outC < outCols; outC += 1) {
      const inR0 = outR * s;
      const inC0 = outC * s;
      const patch: number[][] = [];
      const products: number[][] = [];
      let sum = 0;

      for (let kr = 0; kr < kRows; kr += 1) {
        const pRow: number[] = [];
        const prodRow: number[] = [];
        for (let kc = 0; kc < kCols; kc += 1) {
          const iv = padded[inR0 + kr]?.[inC0 + kc] ?? 0;
          const kv = kernel[kr][kc];
          const prod = iv * kv;
          pRow.push(iv);
          prodRow.push(prod);
          sum += prod;
        }
        patch.push(pRow);
        products.push(prodRow);
      }

      output[outR][outC] = sum;
      steps.push({ outR, outC, inR0, inC0, patch, products, sum });
    }
  }

  return { padded, outRows, outCols, output, steps };
}

// ---------------------------------------------------------------------------
// V20: Unroll Viewer (RNN / LSTM / GRU & Gradient Decay)
// ---------------------------------------------------------------------------

export type RecurrentCellKind = 'rnn' | 'lstm' | 'gru';

export interface UnrollStepInfo {
  t: number;
  token: string;
  gradMagnitude: number;
  clippedGradMagnitude: number;
  gates: string[];
}

export function computeUnrollGradients(
  cell: RecurrentCellKind,
  sequence: string[],
  options?: { decayFactor?: number; clipThreshold?: number }
): UnrollStepInfo[] {
  const n = sequence.length;
  // RNN shrinks rapidly (~0.52^k), GRU moderately (~0.84^k), LSTM preserves cell highway (~0.94^k)
  const defaultDecay = cell === 'rnn' ? 0.52 : cell === 'gru' ? 0.84 : 0.94;
  const decay = options?.decayFactor ?? defaultDecay;
  const clipThreshold = options?.clipThreshold ?? 1.0;

  const gates =
    cell === 'lstm'
      ? ['Forget fₜ', 'Input iₜ', 'Cell c̃ₜ', 'Output oₜ']
      : cell === 'gru'
        ? ['Update zₜ', 'Reset rₜ', 'Candidate h̃ₜ']
        : ['tanh(Wₓxₜ + Wₕhₜ₋₁)'];

  return sequence.map((token, t) => {
    const stepsBack = n - 1 - t;
    const rawMag = Math.pow(decay, stepsBack);
    const clippedMag = Math.min(clipThreshold, rawMag);
    return {
      t,
      token,
      gradMagnitude: rawMag,
      clippedGradMagnitude: clippedMag,
      gates,
    };
  });
}

// ---------------------------------------------------------------------------
// V21: Attention Viewer Helpers
// ---------------------------------------------------------------------------

export function applyCausalMask(weights: number[][]): number[][] {
  return weights.map((row, i) => {
    let sum = 0;
    const masked = row.map((w, j) => {
      const val = j <= i ? Math.max(0, w) : 0;
      sum += val;
      return val;
    });
    if (sum <= 1e-12) return masked;
    return masked.map((v) => v / sum);
  });
}

export function validateAttentionMatrix(
  tokensLen: number,
  matrix: number[][],
  tol = 0.02
): string | null {
  if (matrix.length !== tokensLen) {
    return `Attention matrix has ${matrix.length} rows, expected ${tokensLen} (matching tokens.length)`;
  }
  for (let r = 0; r < matrix.length; r += 1) {
    const row = matrix[r];
    if (row.length !== tokensLen) {
      return `Attention row ${r} has ${row.length} columns, expected ${tokensLen}`;
    }
    const sum = row.reduce((a, b) => a + b, 0);
    if (Math.abs(sum - 1) > tol) {
      return `Attention row ${r} sums to ${sum.toFixed(4)}, expected 1.0 (±${tol})`;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// V22: Tensor Shape Helpers
// ---------------------------------------------------------------------------

export function formatTensorShape(shape: number[]): string {
  return `(${shape.join(', ')})`;
}

export function computeTensorElements(shape: number[]): number {
  if (shape.length === 0) return 0;
  return shape.reduce((acc, d) => acc * Math.max(0, d), 1);
}

export interface TensorBoxMetrics {
  widthPx: number;
  heightPx: number;
  depthLayers: number;
  rankLabel: string;
}

/**
 * Computes responsive visual box dimensions scaled smoothly by tensor dimensions
 * (e.g., [B, C, H, W] -> stack depth ~ C, height ~ H, width ~ W).
 */
export function computeTensorBoxMetrics(shape: number[]): TensorBoxMetrics {
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  const logScale = (d: number, lo: number, hi: number) =>
    clamp(Math.round(lo + (Math.log2(Math.max(1, d)) / 10) * (hi - lo)), lo, hi);

  if (shape.length === 1) {
    return {
      widthPx: logScale(shape[0], 46, 130),
      heightPx: 26,
      depthLayers: 1,
      rankLabel: '1D Vector',
    };
  }
  if (shape.length === 2) {
    return {
      widthPx: logScale(shape[1], 44, 118),
      heightPx: logScale(shape[0], 34, 86),
      depthLayers: 1,
      rankLabel: '2D Matrix / Batch',
    };
  }
  if (shape.length === 3) {
    return {
      widthPx: logScale(shape[2], 42, 108),
      heightPx: logScale(shape[1], 38, 92),
      depthLayers: clamp(Math.round(Math.log2(Math.max(2, shape[0]))), 2, 5),
      rankLabel: '3D Tensor',
    };
  }
  // 4D [B, C, H, W] or higher
  const c = shape[shape.length - 3] ?? 1;
  const h = shape[shape.length - 2] ?? 1;
  const w = shape[shape.length - 1] ?? 1;
  return {
    widthPx: logScale(w, 42, 106),
    heightPx: logScale(h, 40, 96),
    depthLayers: clamp(Math.round(Math.log2(Math.max(2, c))) + 1, 2, 6),
    rankLabel: `${shape.length}D Tensor`,
  };
}
