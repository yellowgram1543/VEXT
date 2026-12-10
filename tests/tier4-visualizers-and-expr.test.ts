import { describe, it, expect } from 'vitest';
import { compareExpression, expressionToLatex } from '@/lib/evaluators/math';
import {
  computeLinearMSE,
  fitLinearOLS,
  generateRegressionData,
  fitPolynomialRidge,
  computePolynomialMSE,
  generateBinaryScores,
  computeConfusionMetrics,
  computeROCCurve,
  generate2DDataset,
  trainClassifier,
} from '@/lib/classical-ml';
import {
  traceTreePrediction,
  layoutDecisionTree,
  generateClusterPoints,
  runKMeansHistory,
  runGmmEmHistory,
} from '@/lib/clustering';
import { VISUALIZER_DATA_SCHEMAS } from '@/content/validation';

describe('Tier 4 Q4: symbolic expression answers', () => {
  it('accepts algebraically equivalent forms across 5 seeded points', () => {
    expect(compareExpression('3 + 2*x', '2*x + 3', ['x']).status).toBe('correct');
    expect(compareExpression('3 + 2x', '2*x + 3', ['x']).status).toBe('correct');
    expect(compareExpression('x^2 + 2*x*y + y^2', '(x + y)^2', ['x', 'y']).status).toBe('correct');
    expect(compareExpression('2*x + 4', '2*x + 3', ['x']).status).toBe('incorrect');
  });

  it('returns parse-error (not incorrect) on invalid syntax or undeclared symbols', () => {
    expect(compareExpression('2*x +', '2*x + 3', ['x']).status).toBe('parse-error');
    expect(compareExpression('2*z + 3', '2*x + 3', ['x']).status).toBe('parse-error');
    expect(expressionToLatex('2*x^2 + 1').ok).toBe(true);
    expect(expressionToLatex('2*x + (').ok).toBe(false);
  });
});

describe('Tier 4 V12: scatter-fit OLS', () => {
  it('recovers exact linear fit and minimizes MSE globally', () => {
    const exact = fitLinearOLS([
      [1, 3],
      [2, 5],
      [3, 7],
    ]);
    expect(exact.w).toBeCloseTo(2, 6);
    expect(exact.b).toBeCloseTo(1, 6);
    expect(exact.mse).toBeCloseTo(0, 6);
    expect(exact.r2).toBeCloseTo(1, 6);

    const noisy: Array<[number, number]> = [
      [1, 2.1],
      [2, 3.9],
      [3, 6.2],
    ];
    const ols = fitLinearOLS(noisy);
    expect(computeLinearMSE(noisy, ols.w + 0.2, ols.b)).toBeGreaterThan(ols.mse);
    expect(computeLinearMSE(noisy, ols.w, ols.b - 0.3)).toBeGreaterThan(ols.mse);
  });
});

describe('Tier 4 V13: fit-lab polynomial + ridge regression', () => {
  it('generates deterministic seeded data and Ridge reduces high-degree validation MSE', () => {
    const d1 = generateRegressionData({ trueFunction: 'sin(2*x)', noise: 0.25, n: 14, seed: 7 });
    const d2 = generateRegressionData({ trueFunction: 'sin(2*x)', noise: 0.25, n: 14, seed: 7 });
    expect(d1.train).toEqual(d2.train);

    const overfit = fitPolynomialRidge(d1.train, 12, 0, d1.xMin, d1.xMax);
    const ridged = fitPolynomialRidge(d1.train, 12, 0.5, d1.xMin, d1.xMax);

    const valOverfit = computePolynomialMSE(overfit, d1.val);
    const valRidged = computePolynomialMSE(ridged, d1.val);
    expect(valRidged).toBeLessThan(valOverfit);
  });
});

describe('Tier 4 V14: threshold-slider metrics & ROC/AUC', () => {
  it('computes exact confusion matrix, precision/recall/F1, and AUC', () => {
    const pos = [0.9, 0.8, 0.75, 0.4];
    const neg = [0.6, 0.3, 0.2, 0.1, 0.05];
    const m = computeConfusionMetrics(pos, neg, 0.5);
    expect(m.tp).toBe(3);
    expect(m.fn).toBe(1);
    expect(m.fp).toBe(1);
    expect(m.tn).toBe(4);
    expect(m.precision).toBeCloseTo(0.75, 6);
    expect(m.recall).toBeCloseTo(0.75, 6);
    expect(m.f1).toBeCloseTo(0.75, 6);

    const perfectRoc = computeROCCurve([0.9, 0.8, 0.7], [0.3, 0.2, 0.1]);
    expect(perfectRoc.auc).toBeCloseTo(1, 6);

    const gen = generateBinaryScores({ nPos: 100, nNeg: 200, separation: 2.0, seed: 3 });
    const genRoc = computeROCCurve(gen.positive, gen.negative);
    expect(genRoc.auc).toBeGreaterThan(0.85);
  });
});

describe('Tier 4 V15: boundary-painter classifiers', () => {
  it('trains logistic, knn, svm-rbf, and tree fast and accurately', () => {
    const blobs = generate2DDataset('blobs', 120, 1);
    const log = trainClassifier('logistic', blobs);
    expect(log.trainAccuracy).toBeGreaterThan(0.9);

    const moons = generate2DDataset('moons', 120, 1);
    const t0 = performance.now();
    const knn = trainClassifier('knn', moons, { k: 5 });
    const svm = trainClassifier('svm-rbf', moons, { C: 2, gamma: 1.5 });
    const tree = trainClassifier('tree', moons, { maxDepth: 4 });
    const elapsed = performance.now() - t0;

    expect(elapsed).toBeLessThan(300);
    expect(knn.trainAccuracy).toBeGreaterThan(0.9);
    expect(svm.trainAccuracy).toBeGreaterThan(0.88);
    expect(tree.trainAccuracy).toBeGreaterThan(0.85);
  });
});

describe('Tier 4 V16: tree-viewer tracer & layout', () => {
  const irisTree = {
    feature: 'petal_length',
    threshold: 2.45,
    gini: 0.667,
    samples: 150,
    left: { leaf: true, class: 'setosa', samples: 50, gini: 0 },
    right: {
      feature: 'petal_width',
      threshold: 1.75,
      samples: 100,
      gini: 0.5,
      left: { leaf: true, class: 'versicolor', samples: 54 },
      right: { leaf: true, class: 'virginica', samples: 46 },
    },
  };

  it('traces root-to-leaf predictions and collapses subtrees cleanly', () => {
    const tr = traceTreePrediction(irisTree, { petal_length: 5.1, petal_width: 1.9 });
    expect(tr.predictedClass).toBe('virginica');
    expect(tr.pathIds).toEqual(['root', 'root.R', 'root.R.R']);

    const fullLayout = layoutDecisionTree(irisTree, new Set());
    expect(fullLayout.nodes.length).toBe(5);

    const collapsedLayout = layoutDecisionTree(irisTree, new Set(['root.R']));
    expect(collapsedLayout.nodes.length).toBe(3);
  });
});

describe('Tier 4 V17: cluster-animator K-Means & GMM-EM', () => {
  it('decreases K-Means inertia and increases GMM-EM log-likelihood deterministically', () => {
    const pts = generateClusterPoints('blobs', 3, 4, 90);
    const km1 = runKMeansHistory({ points: pts, k: 3, seed: 4, init: 'random' });
    const km2 = runKMeansHistory({ points: pts, k: 3, seed: 4, init: 'random' });
    expect(km1).toEqual(km2);
    expect(km1[km1.length - 1].metric).toBeLessThanOrEqual(km1[0].metric);

    const gmm = runGmmEmHistory({ points: pts, k: 3, seed: 4, init: 'kmeans++' });
    expect(gmm[gmm.length - 1].metric).toBeGreaterThanOrEqual(gmm[0].metric);
    expect(gmm[gmm.length - 1].ellipses?.length).toBe(3);
  });
});

describe('Tier 4 Zod visualizer schemas', () => {
  it('validates V12-V17 payloads and rejects malformed inputs', () => {
    expect(
      VISUALIZER_DATA_SCHEMAS['scatter-fit'].safeParse({
        points: [[1, 2], [2, 4]],
        fit: 'linear',
      }).success
    ).toBe(true);
    expect(
      VISUALIZER_DATA_SCHEMAS['scatter-fit'].safeParse({ points: [[1, 2]] }).success
    ).toBe(false);

    expect(
      VISUALIZER_DATA_SCHEMAS['fit-lab'].safeParse({
        trueFunction: 'sin(2*x)',
        degree: { min: 1, max: 12, value: 3 },
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['threshold-slider'].safeParse({
        scores: { generate: { nPos: 100, nNeg: 900, separation: 1.5, seed: 3 } },
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['boundary-painter'].safeParse({
        dataset: 'moons',
        models: ['logistic', 'knn', 'svm-rbf', 'tree'],
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['tree-viewer'].safeParse({
        tree: { leaf: true, class: 'A', samples: 10 },
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['cluster-animator'].safeParse({
        algorithm: 'gmm-em',
        k: 3,
        dataset: 'anisotropic',
      }).success
    ).toBe(true);
  });
});
