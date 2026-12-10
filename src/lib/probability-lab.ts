/**
 * Pure deterministic probability & distribution engine for Tier 3:
 * - V8 `bayes-box`
 * - V9 `distribution-lab` (bernoulli, binomial, uniform, normal, exponential, poisson, beta, normal2d)
 */

// ---------------------------------------------------------------------------
// Seeded PRNG (Mulberry32) & samplers — Rule 0.10 determinism
// ---------------------------------------------------------------------------

export function createSeededRng(seed: number): () => number {
  let state = (Math.floor(seed) || 42) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Marsaglia-Tsang method for Gamma(alpha, 1) with alpha > 0. */
function sampleGamma(rng: () => number, alpha: number): number {
  if (alpha <= 0) return 0;
  if (alpha < 1) {
    const u = Math.max(1e-12, rng());
    return sampleGamma(rng, alpha + 1) * Math.pow(u, 1 / alpha);
  }
  const d = alpha - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (let guard = 0; guard < 10000; guard += 1) {
    let x = sampleStandardNormal(rng);
    let v = 1 + c * x;
    while (v <= 0) {
      x = sampleStandardNormal(rng);
      v = 1 + c * x;
    }
    v = v * v * v;
    const u = Math.max(1e-12, rng());
    if (u < 1 - 0.0331 * (x * x) * (x * x)) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
  return d;
}

// ---------------------------------------------------------------------------
// Special functions (erf, logGamma, regularizedIncompleteBeta)
// ---------------------------------------------------------------------------

/** Abramowitz & Stegun 7.1.26 approximation to erf(x), max error < 1.5e-7. */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

/** Lanczos approximation to ln(Gamma(z)) for z > 0. */
export function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm = z - 1;
  let x = p[0];
  for (let i = 1; i < p.length; i += 1) {
    x += p[i] / (zm + i);
  }
  const t = zm + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

function logChoose(n: number, k: number): number {
  if (k < 0 || k > n) return -Infinity;
  return logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1);
}

/** Regularized incomplete beta I_x(a, b) via Lentz's continued fraction. */
export function regularizedIncompleteBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (a <= 0 || b <= 0) return 0;

  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );

  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(x, a, b)) / a;
  }
  return 1 - (bt * betacf(1 - x, b, a)) / b;
}

function betacf(x: number, a: number, b: number): number {
  const MAXIT = 200;
  const EPS = 3e-12;
  const FPMIN = 1e-30;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m += 1) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

// ---------------------------------------------------------------------------
// V8 Bayes Box
// ---------------------------------------------------------------------------

export interface BayesBoxInput {
  prior: number;
  likelihood: number;
  falsePositive: number;
  population: number;
}

export interface BayesBoxResult {
  tpProb: number;
  fnProb: number;
  fpProb: number;
  tnProb: number;
  tpCount: number;
  fnCount: number;
  fpCount: number;
  tnCount: number;
  evidenceProb: number;
  evidenceCount: number;
  posterior: number;
  posteriorGivenNotE: number;
}

export function computeBayesBox(input: BayesBoxInput): BayesBoxResult {
  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const prior = clamp01(input.prior);
  const likelihood = clamp01(input.likelihood);
  const falsePositive = clamp01(input.falsePositive);
  const pop = Math.max(1, input.population);

  const tpProb = prior * likelihood;
  const fnProb = prior * (1 - likelihood);
  const fpProb = (1 - prior) * falsePositive;
  const tnProb = (1 - prior) * (1 - falsePositive);

  const evidenceProb = tpProb + fpProb;
  const notEvidenceProb = fnProb + tnProb;
  const posterior = evidenceProb > 1e-12 ? tpProb / evidenceProb : 0;
  const posteriorGivenNotE = notEvidenceProb > 1e-12 ? fnProb / notEvidenceProb : 0;

  return {
    tpProb,
    fnProb,
    fpProb,
    tnProb,
    tpCount: tpProb * pop,
    fnCount: fnProb * pop,
    fpCount: fpProb * pop,
    tnCount: tnProb * pop,
    evidenceProb,
    evidenceCount: evidenceProb * pop,
    posterior,
    posteriorGivenNotE,
  };
}

// ---------------------------------------------------------------------------
// V9 Distribution Lab
// ---------------------------------------------------------------------------

export type Distribution1DName =
  | 'bernoulli'
  | 'binomial'
  | 'uniform'
  | 'normal'
  | 'exponential'
  | 'poisson'
  | 'beta';

export type DistributionName = Distribution1DName | 'normal2d';

export interface ParamSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
}

export interface Distribution1DSpec {
  name: Distribution1DName;
  label: string;
  isDiscrete: boolean;
  paramSpecs: ParamSpec[];
  pdf: (x: number, params: Record<string, number>) => number;
  cdf: (x: number, params: Record<string, number>) => number;
  mean: (params: Record<string, number>) => number;
  variance: (params: Record<string, number>) => number;
  domain: (params: Record<string, number>) => [number, number];
  sample: (rng: () => number, params: Record<string, number>) => number;
}

export const DISTRIBUTIONS_1D: Record<Distribution1DName, Distribution1DSpec> = {
  bernoulli: {
    name: 'bernoulli',
    label: 'Bernoulli(p)',
    isDiscrete: true,
    paramSpecs: [{ key: 'p', label: 'p', min: 0.01, max: 0.99, step: 0.01, defaultValue: 0.5 }],
    pdf: (x, { p = 0.5 }) => {
      const k = Math.round(x);
      if (Math.abs(x - k) > 1e-9) return 0;
      if (k === 1) return p;
      if (k === 0) return 1 - p;
      return 0;
    },
    cdf: (x, { p = 0.5 }) => {
      if (x < 0) return 0;
      if (x < 1) return 1 - p;
      return 1;
    },
    mean: ({ p = 0.5 }) => p,
    variance: ({ p = 0.5 }) => p * (1 - p),
    domain: () => [-0.5, 1.5],
    sample: (rng, { p = 0.5 }) => (rng() < p ? 1 : 0),
  },

  binomial: {
    name: 'binomial',
    label: 'Binomial(n, p)',
    isDiscrete: true,
    paramSpecs: [
      { key: 'n', label: 'n', min: 1, max: 40, step: 1, defaultValue: 10 },
      { key: 'p', label: 'p', min: 0.02, max: 0.98, step: 0.02, defaultValue: 0.5 },
    ],
    pdf: (x, { n = 10, p = 0.5 }) => {
      const ni = Math.max(1, Math.round(n));
      const k = Math.round(x);
      if (Math.abs(x - k) > 1e-9 || k < 0 || k > ni) return 0;
      const pc = Math.max(1e-12, Math.min(1 - 1e-12, p));
      return Math.exp(logChoose(ni, k) + k * Math.log(pc) + (ni - k) * Math.log(1 - pc));
    },
    cdf: (x, { n = 10, p = 0.5 }) => {
      const ni = Math.max(1, Math.round(n));
      const kMax = Math.floor(x);
      if (kMax < 0) return 0;
      if (kMax >= ni) return 1;
      let sum = 0;
      for (let k = 0; k <= kMax; k += 1) {
        sum += DISTRIBUTIONS_1D.binomial.pdf(k, { n: ni, p });
      }
      return Math.min(1, sum);
    },
    mean: ({ n = 10, p = 0.5 }) => Math.round(n) * p,
    variance: ({ n = 10, p = 0.5 }) => Math.round(n) * p * (1 - p),
    domain: ({ n = 10 }) => [-0.5, Math.max(1, Math.round(n)) + 0.5],
    sample: (rng, { n = 10, p = 0.5 }) => {
      const ni = Math.max(1, Math.round(n));
      let count = 0;
      for (let i = 0; i < ni; i += 1) {
        if (rng() < p) count += 1;
      }
      return count;
    },
  },

  uniform: {
    name: 'uniform',
    label: 'Uniform(a, b)',
    isDiscrete: false,
    paramSpecs: [
      { key: 'a', label: 'a', min: -5, max: 4, step: 0.25, defaultValue: 0 },
      { key: 'b', label: 'b', min: -4, max: 6, step: 0.25, defaultValue: 1 },
    ],
    pdf: (x, { a = 0, b = 1 }) => {
      const lo = Math.min(a, b - 0.1);
      const hi = Math.max(b, lo + 0.1);
      return x >= lo && x <= hi ? 1 / (hi - lo) : 0;
    },
    cdf: (x, { a = 0, b = 1 }) => {
      const lo = Math.min(a, b - 0.1);
      const hi = Math.max(b, lo + 0.1);
      if (x <= lo) return 0;
      if (x >= hi) return 1;
      return (x - lo) / (hi - lo);
    },
    mean: ({ a = 0, b = 1 }) => {
      const lo = Math.min(a, b - 0.1);
      const hi = Math.max(b, lo + 0.1);
      return (lo + hi) / 2;
    },
    variance: ({ a = 0, b = 1 }) => {
      const lo = Math.min(a, b - 0.1);
      const hi = Math.max(b, lo + 0.1);
      return ((hi - lo) * (hi - lo)) / 12;
    },
    domain: ({ a = 0, b = 1 }) => {
      const lo = Math.min(a, b - 0.1);
      const hi = Math.max(b, lo + 0.1);
      const pad = Math.max(0.5, (hi - lo) * 0.25);
      return [lo - pad, hi + pad];
    },
    sample: (rng, { a = 0, b = 1 }) => {
      const lo = Math.min(a, b - 0.1);
      const hi = Math.max(b, lo + 0.1);
      return lo + rng() * (hi - lo);
    },
  },

  normal: {
    name: 'normal',
    label: 'Normal(μ, σ)',
    isDiscrete: false,
    paramSpecs: [
      { key: 'mu', label: 'μ', min: -4, max: 4, step: 0.1, defaultValue: 0 },
      { key: 'sigma', label: 'σ', min: 0.2, max: 3, step: 0.1, defaultValue: 1 },
    ],
    pdf: (x, { mu = 0, sigma = 1 }) => {
      const s = Math.max(0.05, sigma);
      const z = (x - mu) / s;
      return Math.exp(-0.5 * z * z) / (s * Math.sqrt(2 * Math.PI));
    },
    cdf: (x, { mu = 0, sigma = 1 }) => {
      const s = Math.max(0.05, sigma);
      return 0.5 * (1 + erf((x - mu) / (s * Math.SQRT2)));
    },
    mean: ({ mu = 0 }) => mu,
    variance: ({ sigma = 1 }) => {
      const s = Math.max(0.05, sigma);
      return s * s;
    },
    domain: ({ mu = 0, sigma = 1 }) => {
      const s = Math.max(0.2, sigma);
      return [mu - 4 * s, mu + 4 * s];
    },
    sample: (rng, { mu = 0, sigma = 1 }) => mu + Math.max(0.05, sigma) * sampleStandardNormal(rng),
  },

  exponential: {
    name: 'exponential',
    label: 'Exponential(λ)',
    isDiscrete: false,
    paramSpecs: [{ key: 'lambda', label: 'λ', min: 0.2, max: 4, step: 0.1, defaultValue: 1 }],
    pdf: (x, { lambda = 1 }) => {
      const l = Math.max(0.05, lambda);
      return x >= 0 ? l * Math.exp(-l * x) : 0;
    },
    cdf: (x, { lambda = 1 }) => {
      const l = Math.max(0.05, lambda);
      return x >= 0 ? 1 - Math.exp(-l * x) : 0;
    },
    mean: ({ lambda = 1 }) => 1 / Math.max(0.05, lambda),
    variance: ({ lambda = 1 }) => {
      const l = Math.max(0.05, lambda);
      return 1 / (l * l);
    },
    domain: ({ lambda = 1 }) => [0, Math.min(20, 6 / Math.max(0.2, lambda))],
    sample: (rng, { lambda = 1 }) => {
      const l = Math.max(0.05, lambda);
      return -Math.log(Math.max(1e-12, 1 - rng())) / l;
    },
  },

  poisson: {
    name: 'poisson',
    label: 'Poisson(λ)',
    isDiscrete: true,
    paramSpecs: [{ key: 'lambda', label: 'λ', min: 0.5, max: 18, step: 0.5, defaultValue: 4 }],
    pdf: (x, { lambda = 4 }) => {
      const l = Math.max(0.05, lambda);
      const k = Math.round(x);
      if (Math.abs(x - k) > 1e-9 || k < 0) return 0;
      return Math.exp(k * Math.log(l) - l - logGamma(k + 1));
    },
    cdf: (x, { lambda = 4 }) => {
      const kMax = Math.floor(x);
      if (kMax < 0) return 0;
      let sum = 0;
      for (let k = 0; k <= kMax; k += 1) {
        sum += DISTRIBUTIONS_1D.poisson.pdf(k, { lambda });
      }
      return Math.min(1, sum);
    },
    mean: ({ lambda = 4 }) => Math.max(0.05, lambda),
    variance: ({ lambda = 4 }) => Math.max(0.05, lambda),
    domain: ({ lambda = 4 }) => {
      const l = Math.max(0.5, lambda);
      const hi = Math.max(8, Math.ceil(l + 4 * Math.sqrt(l)));
      return [-0.5, hi + 0.5];
    },
    sample: (rng, { lambda = 4 }) => {
      const l = Math.max(0.05, lambda);
      const limit = Math.exp(-l);
      let k = 0;
      let p = 1;
      do {
        k += 1;
        p *= rng();
      } while (p > limit && k < 500);
      return k - 1;
    },
  },

  beta: {
    name: 'beta',
    label: 'Beta(α, β)',
    isDiscrete: false,
    paramSpecs: [
      { key: 'alpha', label: 'α', min: 0.3, max: 10, step: 0.1, defaultValue: 2 },
      { key: 'beta', label: 'β', min: 0.3, max: 10, step: 0.1, defaultValue: 5 },
    ],
    pdf: (x, { alpha = 2, beta = 5 }) => {
      const a = Math.max(0.1, alpha);
      const b = Math.max(0.1, beta);
      if (x <= 0 || x >= 1) return 0;
      const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
      const val = Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logB);
      return Number.isFinite(val) ? val : 0;
    },
    cdf: (x, { alpha = 2, beta = 5 }) => {
      const a = Math.max(0.1, alpha);
      const b = Math.max(0.1, beta);
      return regularizedIncompleteBeta(x, a, b);
    },
    mean: ({ alpha = 2, beta = 5 }) => alpha / (alpha + beta),
    variance: ({ alpha = 2, beta = 5 }) =>
      (alpha * beta) / ((alpha + beta) * (alpha + beta) * (alpha + beta + 1)),
    domain: () => [0, 1],
    sample: (rng, { alpha = 2, beta = 5 }) => {
      const x = sampleGamma(rng, Math.max(0.1, alpha));
      const y = sampleGamma(rng, Math.max(0.1, beta));
      return x + y > 0 ? x / (x + y) : 0.5;
    },
  },
};

export function sample1D(
  dist: Distribution1DName,
  params: Record<string, number>,
  n: number,
  seed = 42
): number[] {
  const spec = DISTRIBUTIONS_1D[dist];
  const rng = createSeededRng(seed);
  const count = Math.max(0, Math.min(20000, Math.floor(n)));
  const out: number[] = new Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = spec.sample(rng, params);
  }
  return out;
}

export function sampleCLTMeans(
  dist: Distribution1DName,
  params: Record<string, number>,
  sampleSize: number,
  numTrials: number,
  seed = 42
): number[] {
  const spec = DISTRIBUTIONS_1D[dist];
  const rng = createSeededRng(seed + 101);
  const k = Math.max(1, Math.min(200, Math.floor(sampleSize)));
  const trials = Math.max(10, Math.min(3000, Math.floor(numTrials)));
  const means: number[] = new Array(trials);
  for (let t = 0; t < trials; t += 1) {
    let sum = 0;
    for (let i = 0; i < k; i += 1) {
      sum += spec.sample(rng, params);
    }
    means[t] = sum / k;
  }
  return means;
}

export interface HistogramBin {
  x0: number;
  x1: number;
  center: number;
  count: number;
  density: number;
}

export function buildHistogram(
  samples: number[],
  xMin: number,
  xMax: number,
  isDiscrete: boolean,
  numBins = 24
): HistogramBin[] {
  if (samples.length === 0) return [];
  if (isDiscrete) {
    const kMin = Math.max(0, Math.ceil(xMin));
    const kMax = Math.floor(xMax);
    const bins: HistogramBin[] = [];
    const counts = new Map<number, number>();
    for (const v of samples) {
      const k = Math.round(v);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    for (let k = kMin; k <= kMax; k += 1) {
      const c = counts.get(k) ?? 0;
      bins.push({
        x0: k - 0.35,
        x1: k + 0.35,
        center: k,
        count: c,
        density: c / samples.length,
      });
    }
    return bins;
  }

  const width = (xMax - xMin) / numBins || 1;
  const counts = new Array<number>(numBins).fill(0);
  for (const v of samples) {
    if (v < xMin || v > xMax) continue;
    const idx = Math.min(numBins - 1, Math.max(0, Math.floor((v - xMin) / width)));
    counts[idx] += 1;
  }
  return counts.map((c, idx) => {
    const x0 = xMin + idx * width;
    const x1 = x0 + width;
    return {
      x0,
      x1,
      center: (x0 + x1) / 2,
      count: c,
      density: c / (samples.length * width),
    };
  });
}

// ---------------------------------------------------------------------------
// 2D Normal helpers (Cholesky sampling & confidence ellipses)
// ---------------------------------------------------------------------------

export interface Normal2DParams {
  mu: [number, number];
  cov: [[number, number], [number, number]];
}

export function sanitizeNormal2D(params: Normal2DParams): {
  mu: [number, number];
  s11: number;
  s22: number;
  s12: number;
  rho: number;
  l11: number;
  l21: number;
  l22: number;
} {
  const mu: [number, number] = [params.mu[0] ?? 0, params.mu[1] ?? 0];
  const s11 = Math.max(0.05, params.cov[0][0]);
  const s22 = Math.max(0.05, params.cov[1][1]);
  const rawOff = (params.cov[0][1] + params.cov[1][0]) / 2;
  const maxOff = 0.96 * Math.sqrt(s11 * s22);
  const s12 = Math.max(-maxOff, Math.min(maxOff, rawOff));
  const rho = s12 / Math.sqrt(s11 * s22);

  // Cholesky L such that L * L^T = Cov
  const l11 = Math.sqrt(s11);
  const l21 = s12 / l11;
  const l22 = Math.sqrt(Math.max(1e-9, s22 - l21 * l21));
  return { mu, s11, s22, s12, rho, l11, l21, l22 };
}

export function sampleNormal2D(
  params: Normal2DParams,
  n: number,
  seed = 42
): Array<[number, number]> {
  const { mu, l11, l21, l22 } = sanitizeNormal2D(params);
  const rng = createSeededRng(seed);
  const count = Math.max(0, Math.min(5000, Math.floor(n)));
  const pts: Array<[number, number]> = new Array(count);
  for (let i = 0; i < count; i += 1) {
    const z1 = sampleStandardNormal(rng);
    const z2 = sampleStandardNormal(rng);
    pts[i] = [mu[0] + l11 * z1, mu[1] + l21 * z1 + l22 * z2];
  }
  return pts;
}

/**
 * Generates closed polygon points for the k-sigma Mahalanobis ellipse `(x-mu)^T Cov^-1 (x-mu) = k^2`.
 */
export function normal2DEllipsePoints(
  params: Normal2DParams,
  kSigma: number,
  segments = 72
): Array<[number, number]> {
  const { mu, l11, l21, l22 } = sanitizeNormal2D(params);
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= segments; i += 1) {
    const theta = (2 * Math.PI * i) / segments;
    const ux = kSigma * Math.cos(theta);
    const uy = kSigma * Math.sin(theta);
    pts.push([mu[0] + l11 * ux, mu[1] + l21 * ux + l22 * uy]);
  }
  return pts;
}
