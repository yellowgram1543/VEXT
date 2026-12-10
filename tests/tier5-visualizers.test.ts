import { describe, it, expect } from 'vitest';
import {
  createMlp,
  trainMlpSteps,
  evaluateMlpDataset,
  computeConvOutputSize,
  computeConv2D,
  CONV_PRESETS,
  computeUnrollGradients,
  applyCausalMask,
  validateAttentionMatrix,
  computeTensorBoxMetrics,
  computeTensorElements,
} from '@/lib/deep-learning';
import { generate2DDataset } from '@/lib/classical-ml';
import { checkBlockAnswer } from '@/lib/block-grading';
import { VISUALIZER_DATA_SCHEMAS } from '@/content/validation';

describe('Tier 5 V18: nn-playground MLP engine', () => {
  it('initializes deterministically and reduces binary cross-entropy loss during training', () => {
    const n1 = createMlp([4, 2], 'tanh', 0);
    const n2 = createMlp([4, 2], 'tanh', 0);
    expect(n1).toEqual(n2);

    const pts = generate2DDataset('blobs', 80, 1);
    const train = pts.slice(0, 60);
    const test = pts.slice(60);

    const before = evaluateMlpDataset(n1, train);
    const { network: trained } = trainMlpSteps(n1, train, test, 0.15, 60);
    const after = evaluateMlpDataset(trained, train);

    expect(after.loss).toBeLessThan(before.loss * 0.5);
    expect(after.accuracy).toBeGreaterThan(0.85);
  });
});

describe('Tier 5 V19: conv-stepper 2D convolution', () => {
  it('matches output-size formula and computes exact vertical-edge feature map', () => {
    expect(computeConvOutputSize(5, 3, 0, 1)).toBe(3);
    expect(computeConvOutputSize(5, 3, 1, 1)).toBe(5);
    expect(computeConvOutputSize(5, 3, 0, 2)).toBe(2);

    const ring = [
      [0, 0, 0, 0, 0],
      [0, 1, 1, 1, 0],
      [0, 1, 0, 1, 0],
      [0, 1, 1, 1, 0],
      [0, 0, 0, 0, 0],
    ];
    const conv = computeConv2D(ring, CONV_PRESETS['edge-vertical'].kernel, 1, 0);
    expect(conv.outRows).toBe(3);
    expect(conv.outCols).toBe(3);
    expect(conv.steps.length).toBe(9);
    // Symmetric ring convolved with vertical-edge kernel [1,0,-1] gives left=-2, center=0, right=+2 on middle row
    expect(conv.output[1]).toEqual([-2, 0, 2]);
  });
});

describe('Tier 5 V20: unroll-viewer gradients', () => {
  it('shows RNN vanishing gradients vs LSTM preservation and clipping of exploding gradients', () => {
    const seq = ['the', 'cat', 'sat', 'on', 'the', 'mat'];
    const rnn = computeUnrollGradients('rnn', seq);
    const lstm = computeUnrollGradients('lstm', seq);

    expect(rnn[0].gradMagnitude).toBeLessThan(0.1);
    expect(lstm[0].gradMagnitude).toBeGreaterThan(0.5);

    const exploding = computeUnrollGradients('rnn', seq, { decayFactor: 1.5, clipThreshold: 1.0 });
    expect(exploding[0].gradMagnitude).toBeGreaterThan(5);
    expect(exploding[0].clippedGradMagnitude).toBe(1.0);
  });
});

describe('Tier 5 V21: attention-viewer validation & causal mask', () => {
  it('validates row sums and applies causal mask with row renormalization', () => {
    const weights = [
      [0.5, 0.3, 0.2],
      [0.2, 0.6, 0.2],
      [0.1, 0.3, 0.6],
    ];
    expect(validateAttentionMatrix(3, weights)).toBeNull();
    expect(
      validateAttentionMatrix(3, [
        [0.5, 0.5, 0.5],
        [0.2, 0.6, 0.2],
        [0.1, 0.3, 0.6],
      ])
    ).not.toBeNull();

    const masked = applyCausalMask(weights);
    expect(masked[0]).toEqual([1, 0, 0]);
    expect(masked[1][2]).toBe(0);
    expect(masked[1][0] + masked[1][1]).toBeCloseTo(1, 6);
    expect(masked[2][0] + masked[2][1] + masked[2][2]).toBeCloseTo(1, 6);
  });
});

describe('Tier 5 V22: tensor-shape metrics & server grading', () => {
  it('computes element counts, scaled box metrics, and grades quiz shapes via block-grading', () => {
    expect(computeTensorElements([32, 16, 14, 14])).toBe(32 * 16 * 14 * 14);
    const box4d = computeTensorBoxMetrics([32, 16, 14, 14]);
    expect(box4d.depthLayers).toBeGreaterThan(1);
    const box1d = computeTensorBoxMetrics([128]);
    expect(box1d.depthLayers).toBe(1);

    const block = {
      id: 'gal-v22-tensor-shape',
      type: 'visualizer',
      data: {
        lens: 'tensor-shape',
        visualizerData: {
          steps: [
            { label: 'Input', shape: [32, 3, 28, 28] },
            { label: 'Conv', shape: [32, 16, 28, 28] },
            { label: 'Pool', shape: [32, 16, 14, 14] },
          ],
          quiz: [{ atStep: 2, answer: [32, 16, 14, 14] }],
        },
      },
    };

    expect(checkBlockAnswer(block, { atStep: 2, shape: '32, 16, 14, 14' }).correct).toBe(true);
    const wrong = checkBlockAnswer(block, { atStep: 2, shape: '32, 16, 28, 28' });
    expect(wrong.correct).toBe(false);
    expect(wrong.reveal).toEqual([32, 16, 14, 14]);
  });
});

describe('Tier 5 Zod visualizer schemas', () => {
  it('accepts valid V18-V22 payloads and enforces attention row-sum = 1', () => {
    expect(
      VISUALIZER_DATA_SCHEMAS['nn-playground'].safeParse({
        dataset: 'circles',
        hiddenLayers: [4, 2],
        activation: 'tanh',
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['conv-stepper'].safeParse({
        input: [[1, 0], [0, 1]],
        kernel: [[1]],
      }).success
    ).toBe(true);
    expect(
      VISUALIZER_DATA_SCHEMAS['conv-stepper'].safeParse({ kernel: [[1]] }).success
    ).toBe(false);

    expect(
      VISUALIZER_DATA_SCHEMAS['unroll-viewer'].safeParse({
        cell: 'lstm',
        sequence: ['a', 'b'],
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['attention-viewer'].safeParse({
        tokens: ['a', 'b'],
        weights: [[0.7, 0.3], [0.4, 0.6]],
      }).success
    ).toBe(true);
    expect(
      VISUALIZER_DATA_SCHEMAS['attention-viewer'].safeParse({
        tokens: ['a', 'b'],
        weights: [[0.7, 0.7], [0.4, 0.6]],
      }).success
    ).toBe(false);

    expect(
      VISUALIZER_DATA_SCHEMAS['tensor-shape'].safeParse({
        steps: [{ label: 'Input', shape: [32, 3, 28, 28] }],
        quiz: [{ atStep: 0, answer: [32, 3, 28, 28] }],
      }).success
    ).toBe(true);
  });
});
