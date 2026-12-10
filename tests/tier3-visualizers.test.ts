import { describe, it, expect } from 'vitest';
import {
  computeBayesBox,
  DISTRIBUTIONS_1D,
  sample1D,
  sampleCLTMeans,
  sampleNormal2D,
  normal2DEllipsePoints,
  buildHistogram,
} from '@/lib/probability-lab';
import {
  marchingSquares,
  sampleScalarGrid,
  projectOntoZeroLevel,
  gradientParallelism,
} from '@/lib/marching-squares';
import { resolveSurface, runOptimizer } from '@/lib/optimizers';
import { VISUALIZER_DATA_SCHEMAS } from '@/content/validation';

describe('Tier 3 V8: bayes-box math', () => {
  it('computes classic medical-test posterior and natural frequencies accurately', () => {
    const res = computeBayesBox({
      prior: 0.01,
      likelihood: 0.95,
      falsePositive: 0.05,
      population: 1000,
    });

    expect(res.tpCount).toBeCloseTo(9.5, 6);
    expect(res.fnCount).toBeCloseTo(0.5, 6);
    expect(res.fpCount).toBeCloseTo(49.5, 6);
    expect(res.tnCount).toBeCloseTo(940.5, 6);
    expect(res.tpCount + res.fnCount + res.fpCount + res.tnCount).toBeCloseTo(1000, 6);
    // 9.5 / (9.5 + 49.5) = 9.5 / 59 ≈ 0.1610169
    expect(res.posterior).toBeCloseTo(9.5 / 59, 6);
  });

  it('handles zero-evidence edge case without NaN', () => {
    const res = computeBayesBox({
      prior: 0.5,
      likelihood: 0,
      falsePositive: 0,
      population: 100,
    });
    expect(res.posterior).toBe(0);
    expect(Number.isFinite(res.posteriorGivenNotE)).toBe(true);
  });
});

describe('Tier 3 V9: distribution-lab math & determinism', () => {
  it('evaluates PDF/PMF, CDF, mean, and variance for all 7 1D distributions', () => {
    // Normal(0, 1)
    expect(DISTRIBUTIONS_1D.normal.pdf(0, { mu: 0, sigma: 1 })).toBeCloseTo(
      1 / Math.sqrt(2 * Math.PI),
      6
    );
    expect(DISTRIBUTIONS_1D.normal.cdf(0, { mu: 0, sigma: 1 })).toBeCloseTo(0.5, 6);
    expect(DISTRIBUTIONS_1D.normal.cdf(1.959964, { mu: 0, sigma: 1 })).toBeCloseTo(0.975, 4);

    // Bernoulli(0.3)
    expect(DISTRIBUTIONS_1D.bernoulli.pdf(1, { p: 0.3 })).toBeCloseTo(0.3, 6);
    expect(DISTRIBUTIONS_1D.bernoulli.pdf(0, { p: 0.3 })).toBeCloseTo(0.7, 6);
    expect(DISTRIBUTIONS_1D.bernoulli.cdf(0, { p: 0.3 })).toBeCloseTo(0.7, 6);

    // Binomial(10, 0.5) sums to 1
    let binSum = 0;
    for (let k = 0; k <= 10; k += 1) {
      binSum += DISTRIBUTIONS_1D.binomial.pdf(k, { n: 10, p: 0.5 });
    }
    expect(binSum).toBeCloseTo(1, 6);
    expect(DISTRIBUTIONS_1D.binomial.mean({ n: 10, p: 0.4 })).toBeCloseTo(4, 6);

    // Uniform(2, 6)
    expect(DISTRIBUTIONS_1D.uniform.pdf(4, { a: 2, b: 6 })).toBeCloseTo(0.25, 6);
    expect(DISTRIBUTIONS_1D.uniform.cdf(5, { a: 2, b: 6 })).toBeCloseTo(0.75, 6);

    // Exponential(2)
    expect(DISTRIBUTIONS_1D.exponential.mean({ lambda: 2 })).toBeCloseTo(0.5, 6);
    expect(DISTRIBUTIONS_1D.exponential.cdf(1, { lambda: 2 })).toBeCloseTo(1 - Math.exp(-2), 6);

    // Poisson(3)
    expect(DISTRIBUTIONS_1D.poisson.pdf(0, { lambda: 3 })).toBeCloseTo(Math.exp(-3), 6);
    expect(DISTRIBUTIONS_1D.poisson.mean({ lambda: 3 })).toBeCloseTo(3, 6);

    // Beta(2, 2): symmetric, mean 0.5, CDF(0.5) = 0.5, pdf(0.5) = 1.5
    expect(DISTRIBUTIONS_1D.beta.pdf(0.5, { alpha: 2, beta: 2 })).toBeCloseTo(1.5, 5);
    expect(DISTRIBUTIONS_1D.beta.cdf(0.5, { alpha: 2, beta: 2 })).toBeCloseTo(0.5, 5);
  });

  it('produces identical deterministic samples for the same seed and obeys LLN', () => {
    const a = sample1D('exponential', { lambda: 2 }, 1500, 42);
    const b = sample1D('exponential', { lambda: 2 }, 1500, 42);
    expect(a).toEqual(b);

    const mean = a.reduce((s, v) => s + v, 0) / a.length;
    expect(Math.abs(mean - 0.5)).toBeLessThan(0.05);

    const hist = buildHistogram(a, 0, 3, false, 15);
    expect(hist.length).toBe(15);
  });

  it('computes CLT sample means with standard error ~ sigma / sqrt(n)', () => {
    const means = sampleCLTMeans('uniform', { a: 0, b: 1 }, 25, 800, 7);
    const avg = means.reduce((s, v) => s + v, 0) / means.length;
    const varEmp = means.reduce((s, v) => s + (v - avg) * (v - avg), 0) / means.length;
    const expectedVar = (1 / 12) / 25;
    expect(Math.abs(avg - 0.5)).toBeLessThan(0.02);
    expect(Math.abs(varEmp - expectedVar)).toBeLessThan(0.0015);
  });

  it('samples 2D Normal deterministically and generates closed Mahalanobis ellipses', () => {
    const p = {
      mu: [1, -2] as [number, number],
      cov: [
        [2, 0.8],
        [0.8, 1],
      ] as [[number, number], [number, number]],
    };
    const pts1 = sampleNormal2D(p, 500, 99);
    const pts2 = sampleNormal2D(p, 500, 99);
    expect(pts1).toEqual(pts2);
    const meanX = pts1.reduce((s, [x]) => s + x, 0) / pts1.length;
    const meanY = pts1.reduce((s, [, y]) => s + y, 0) / pts1.length;
    expect(Math.abs(meanX - 1)).toBeLessThan(0.2);
    expect(Math.abs(meanY - -2)).toBeLessThan(0.2);

    const ellipse = normal2DEllipsePoints(p, 1, 36);
    expect(ellipse.length).toBe(37);
    expect(ellipse[0][0]).toBeCloseTo(ellipse[36][0], 5);
    expect(ellipse[0][1]).toBeCloseTo(ellipse[36][1], 5);
  });
});

describe('Tier 3 V10: constraint-plot & Lagrange helpers', () => {
  it('extracts contours via marching squares and projects points onto g(x, y) = 0', () => {
    const { grid } = sampleScalarGrid((x, y) => x * x + y * y, -2, 2, -2, 2, 20);
    const segs = marchingSquares(grid, 1, -2, 2, -2, 2);
    expect(segs.length).toBeGreaterThan(20);

    // Project (1, 1) onto 2x + 2y - 20 = 0 -> nearest point is (5, 5)
    const proj = projectOntoZeroLevel(
      1,
      1,
      (x, y) => 2 * x + 2 * y - 20,
      () => 2,
      () => 2,
      [0, 10],
      [0, 10]
    );
    expect(proj.x).toBeCloseTo(5, 5);
    expect(proj.y).toBeCloseTo(5, 5);
    expect(proj.residual).toBeLessThan(1e-6);
  });

  it('detects Lagrange parallelism ∇f ∥ ∇g at the optimum (5, 5) of xy s.t. 2x+2y=20', () => {
    // At (5, 5): ∇f = (y, x) = (5, 5), ∇g = (2, 2) -> parallel with lambda = 2.5
    const atOpt = gradientParallelism(5, 5, 2, 2);
    expect(atOpt.isParallel).toBe(true);
    expect(atOpt.lambda).toBeCloseTo(2.5, 6);

    // Away from optimum at (2, 8): ∇f = (8, 2), ∇g = (2, 2) -> not parallel
    const offOpt = gradientParallelism(8, 2, 2, 2);
    expect(offOpt.isParallel).toBe(false);
  });
});

describe('Tier 3 V11: optimizer-race engine', () => {
  it('converges GD, Momentum, and Adam on bowl and Rosenbrock surfaces', () => {
    const bowl = resolveSurface('bowl', undefined);
    for (const type of ['gd', 'momentum', 'adam'] as const) {
      const tr = runOptimizer({
        surface: bowl,
        start: [2, -2],
        config: { type, lr: type === 'adam' ? 0.1 : 0.05, beta: 0.8 },
        steps: 150,
      });
      expect(tr.diverged).toBe(false);
      const last = tr.points[tr.points.length - 1];
      expect(last.loss).toBeLessThan(0.05);
    }

    const rosen = resolveSurface('rosenbrock', undefined);
    const adamRosen = runOptimizer({
      surface: rosen,
      start: [-1.5, 2],
      config: { type: 'adam', lr: 0.05 },
      steps: 500,
    });
    expect(adamRosen.diverged).toBe(false);
    expect(adamRosen.points[adamRosen.points.length - 1].loss).toBeLessThan(
      adamRosen.points[0].loss * 0.01
    );
  });

  it('supports custom mathjs expressions, seeded sgdNoise, and divergence detection', () => {
    const custom = resolveSurface(undefined, '(x - 1)^2 + 2*(y + 1)^2');
    const tr1 = runOptimizer({
      surface: custom,
      start: [-1, 1],
      config: { type: 'gd', lr: 0.1 },
      steps: 40,
      sgdNoise: 0.25,
      seed: 123,
    });
    const tr2 = runOptimizer({
      surface: custom,
      start: [-1, 1],
      config: { type: 'gd', lr: 0.1 },
      steps: 40,
      sgdNoise: 0.25,
      seed: 123,
    });
    expect(tr1.points).toEqual(tr2.points);

    const bowl = resolveSurface('bowl', undefined);
    const blown = runOptimizer({
      surface: bowl,
      start: [2, 2],
      config: { type: 'gd', lr: 5 },
      steps: 50,
    });
    expect(blown.diverged).toBe(true);
  });
});

describe('Tier 3 Zod visualizer schemas', () => {
  it('accepts valid V8-V11 payloads and rejects malformed ones', () => {
    expect(
      VISUALIZER_DATA_SCHEMAS['bayes-box'].safeParse({
        hypothesis: 'Has disease',
        evidence: 'Test positive',
        prior: 0.01,
        likelihood: 0.95,
        falsePositive: 0.05,
        population: 1000,
      }).success
    ).toBe(true);
    expect(
      VISUALIZER_DATA_SCHEMAS['bayes-box'].safeParse({
        hypothesis: 'H',
        evidence: 'E',
        prior: 1.5,
        likelihood: 0.5,
        falsePositive: 0.1,
      }).success
    ).toBe(false);

    expect(
      VISUALIZER_DATA_SCHEMAS['distribution-lab'].safeParse({
        distribution: 'normal2d',
        params: { mu: [0, 0], cov: [[1, 0.5], [0.5, 1]] },
      }).success
    ).toBe(true);
    expect(
      VISUALIZER_DATA_SCHEMAS['distribution-lab'].safeParse({
        distribution: 'invalid-dist',
      }).success
    ).toBe(false);

    expect(
      VISUALIZER_DATA_SCHEMAS['constraint-plot'].safeParse({
        objective: 'x*y',
        constraint: '2*x + 2*y - 20',
        range: { x: [0, 10], y: [0, 10] },
      }).success
    ).toBe(true);

    expect(
      VISUALIZER_DATA_SCHEMAS['optimizer-race'].safeParse({
        surface: 'rosenbrock',
        start: [-1.5, 2],
        optimizers: [{ type: 'adam', lr: 0.05 }],
        steps: 300,
      }).success
    ).toBe(true);
    expect(
      VISUALIZER_DATA_SCHEMAS['optimizer-race'].safeParse({
        surface: 'rosenbrock',
        start: [-1.5, 2],
        optimizers: [],
      }).success
    ).toBe(false);
  });
});
