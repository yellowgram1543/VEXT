/**
 * Pure deterministic Tree & Clustering engines for Tier 4 visualizers:
 * - V16 `tree-viewer`: decision tree layout & prediction path tracer
 * - V17 `cluster-animator`: K-Means (random & k-means++) and 2D GMM-EM step histories
 */

import {
  createSeededRng,
  normal2DEllipsePoints,
  sampleStandardNormal,
} from '@/lib/probability-lab';

// ---------------------------------------------------------------------------
// V16: Tree Viewer
// ---------------------------------------------------------------------------

export interface DecisionTreeNode {
  leaf?: boolean;
  feature?: string;
  threshold?: number;
  gini?: number;
  samples?: number;
  class?: string | number;
  value?: number[];
  left?: DecisionTreeNode;
  right?: DecisionTreeNode;
}

export interface TreePredictionStep {
  nodeId: string;
  feature?: string;
  threshold?: number;
  sampleValue?: number;
  direction?: 'left' | 'right';
  leafClass?: string | number;
}

export function traceTreePrediction(
  root: DecisionTreeNode,
  sample: Record<string, number>
): {
  pathIds: string[];
  steps: TreePredictionStep[];
  predictedClass: string | number | null;
} {
  const pathIds: string[] = [];
  const steps: TreePredictionStep[] = [];

  let cur: DecisionTreeNode | undefined = root;
  let id = 'root';
  let guard = 0;

  while (cur && guard < 64) {
    guard += 1;
    pathIds.push(id);

    const isLeaf = cur.leaf || (!cur.left && !cur.right);
    if (isLeaf) {
      steps.push({ nodeId: id, leafClass: cur.class ?? 'Leaf' });
      return { pathIds, steps, predictedClass: cur.class ?? null };
    }

    const feat: string = cur.feature ?? '';
    const thresh: number = cur.threshold ?? 0;
    const val: number | undefined = sample[feat];
    if (val === undefined || !Number.isFinite(val)) {
      steps.push({ nodeId: id, feature: feat, threshold: thresh });
      return { pathIds, steps, predictedClass: null };
    }

    const goLeft: boolean = val <= thresh;
    const nextNode: DecisionTreeNode | undefined = goLeft ? cur.left : cur.right;
    steps.push({
      nodeId: id,
      feature: feat,
      threshold: thresh,
      sampleValue: val,
      direction: goLeft ? 'left' : 'right',
    });

    cur = nextNode;
    id = `${id}.${goLeft ? 'L' : 'R'}`;
  }

  return { pathIds, steps, predictedClass: null };
}

export interface LaidOutTreeNode {
  id: string;
  node: DecisionTreeNode;
  x: number;
  y: number;
  depth: number;
  parentId: string | null;
  branch?: 'left' | 'right';
  hasChildren: boolean;
  isCollapsed: boolean;
}

/**
 * Computes clean non-overlapping top-down coordinates via in-order leaf slot assignment.
 */
export function layoutDecisionTree(
  root: DecisionTreeNode,
  collapsedIds: ReadonlySet<string>
): { nodes: LaidOutTreeNode[]; width: number; height: number } {
  const nodeW = 156;
  const xGap = 24;
  const yGap = 112;
  const padX = 24;
  const padY = 24;

  const nodes: LaidOutTreeNode[] = [];
  let leafIndex = 0;
  let maxDepth = 0;

  function dfs(
    node: DecisionTreeNode,
    id: string,
    depth: number,
    parentId: string | null,
    branch?: 'left' | 'right'
  ): number {
    if (depth > maxDepth) maxDepth = depth;
    const hasChildren = Boolean(!node.leaf && (node.left || node.right));
    const isCollapsed = hasChildren && collapsedIds.has(id);

    let xCenter: number;
    if (!hasChildren || isCollapsed) {
      xCenter = padX + nodeW / 2 + leafIndex * (nodeW + xGap);
      leafIndex += 1;
    } else {
      const childXs: number[] = [];
      if (node.left) childXs.push(dfs(node.left, `${id}.L`, depth + 1, id, 'left'));
      if (node.right) childXs.push(dfs(node.right, `${id}.R`, depth + 1, id, 'right'));
      xCenter =
        childXs.length > 0
          ? (childXs[0] + childXs[childXs.length - 1]) / 2
          : padX + nodeW / 2 + leafIndex * (nodeW + xGap);
    }

    nodes.push({
      id,
      node,
      x: xCenter,
      y: padY + 42 + depth * yGap,
      depth,
      parentId,
      branch,
      hasChildren,
      isCollapsed,
    });

    return xCenter;
  }

  dfs(root, 'root', 0, null);

  const width = Math.max(360, padX * 2 + Math.max(1, leafIndex) * (nodeW + xGap) - xGap);
  const height = Math.max(220, padY * 2 + 88 + maxDepth * yGap);
  return { nodes, width, height };
}

// ---------------------------------------------------------------------------
// V17: Cluster Animator (K-Means & 2D GMM-EM)
// ---------------------------------------------------------------------------

export type ClusterAlgorithm = 'kmeans' | 'gmm-em';
export type ClusterDatasetKind = 'blobs' | 'anisotropic' | 'circles' | 'moons' | 'varied';

export function generateClusterPoints(
  dataset: ClusterDatasetKind,
  k: number,
  seed: number,
  n = 120
): Array<[number, number]> {
  const rng = createSeededRng(seed);
  const pts: Array<[number, number]> = [];
  const clusters = Math.max(2, Math.min(6, Math.round(k)));

  if (dataset === 'moons') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < half; i += 1) {
      const a = (Math.PI * i) / Math.max(1, half - 1);
      pts.push([Math.cos(a) * 1.4 - 0.5 + 0.14 * sampleStandardNormal(rng), Math.sin(a) * 1.4 - 0.2 + 0.14 * sampleStandardNormal(rng)]);
      pts.push([1.4 - Math.cos(a) * 1.4 - 0.5 + 0.14 * sampleStandardNormal(rng), 0.5 - Math.sin(a) * 1.4 - 0.2 + 0.14 * sampleStandardNormal(rng)]);
    }
    return pts;
  }

  if (dataset === 'circles') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < half; i += 1) {
      const t0 = rng() * 2 * Math.PI;
      const r0 = 0.65 + 0.12 * sampleStandardNormal(rng);
      pts.push([r0 * Math.cos(t0), r0 * Math.sin(t0)]);
      const t1 = rng() * 2 * Math.PI;
      const r1 = 1.85 + 0.15 * sampleStandardNormal(rng);
      pts.push([r1 * Math.cos(t1), r1 * Math.sin(t1)]);
    }
    return pts;
  }

  // Blobs, anisotropic, or varied
  const perCluster = Math.max(8, Math.floor(n / clusters));
  for (let c = 0; c < clusters; c += 1) {
    const angle = (2 * Math.PI * c) / clusters + 0.35;
    const radius = 1.55;
    const cx = radius * Math.cos(angle);
    const cy = radius * Math.sin(angle);
    const spread = dataset === 'varied' ? 0.25 + 0.28 * (c % 3) : 0.42;

    for (let i = 0; i < perCluster; i += 1) {
      let dx = sampleStandardNormal(rng) * spread;
      let dy = sampleStandardNormal(rng) * spread;
      if (dataset === 'anisotropic') {
        // Stretch diagonally to show GMM's elliptical advantage over K-Means
        const u = dx * 1.5;
        const v = dy * 0.42;
        dx = u * Math.cos(0.75) - v * Math.sin(0.75);
        dy = u * Math.sin(0.75) + v * Math.cos(0.75);
      }
      pts.push([cx + dx, cy + dy]);
    }
  }
  return pts;
}

export interface ClusterFrame {
  iteration: number;
  phase: 'init' | 'assign' | 'update';
  centers: Array<[number, number]>;
  assignments: number[];
  /** Soft responsibilities `[pointIdx][clusterIdx]` for GMM-EM */
  responsibilities?: number[][];
  /** 1-sigma & 2-sigma ellipses per cluster for GMM-EM */
  ellipses?: Array<{ k1: Array<[number, number]>; k2: Array<[number, number]> }>;
  /** Inertia (for K-Means) or Log-Likelihood (for GMM-EM) */
  metric: number;
}

function pickInitialCenters(
  points: Array<[number, number]>,
  k: number,
  init: 'random' | 'kmeans++',
  rng: () => number
): Array<[number, number]> {
  const n = points.length;
  const chosen: Array<[number, number]> = [];
  if (n === 0) return chosen;

  if (init === 'kmeans++') {
    const first = Math.floor(rng() * n);
    chosen.push([points[first][0], points[first][1]]);
    while (chosen.length < k) {
      const dists = points.map(([px, py]) => {
        let best = Infinity;
        for (const [cx, cy] of chosen) {
          const d = (px - cx) * (px - cx) + (py - cy) * (py - cy);
          if (d < best) best = d;
        }
        return best;
      });
      const sum = dists.reduce((a, b) => a + b, 0);
      if (sum <= 1e-12) {
        const idx = Math.floor(rng() * n);
        chosen.push([points[idx][0], points[idx][1]]);
      } else {
        let r = rng() * sum;
        let pick = n - 1;
        for (let i = 0; i < n; i += 1) {
          r -= dists[i];
          if (r <= 0) {
            pick = i;
            break;
          }
        }
        chosen.push([points[pick][0], points[pick][1]]);
      }
    }
    return chosen;
  }

  // Random unique points from the dataset
  const used = new Set<number>();
  for (let i = 0; i < k && used.size < n; i += 1) {
    let idx = Math.floor(rng() * n);
    let guard = 0;
    while (used.has(idx) && guard < 100) {
      idx = Math.floor(rng() * n);
      guard += 1;
    }
    used.add(idx);
    chosen.push([points[idx][0], points[idx][1]]);
  }
  return chosen;
}

export function runKMeansHistory(params: {
  points: Array<[number, number]>;
  k: number;
  seed: number;
  init?: 'random' | 'kmeans++';
  maxIter?: number;
}): ClusterFrame[] {
  const { points, seed, init = 'random', maxIter = 20 } = params;
  const k = Math.max(1, Math.min(points.length, Math.round(params.k)));
  const rng = createSeededRng(seed + 77);

  let centers = pickInitialCenters(points, k, init, rng);
  let assignments = new Array<number>(points.length).fill(0);

  const computeAssignments = (ctrs: Array<[number, number]>) => {
    let inertia = 0;
    const asgn = points.map(([px, py]) => {
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let c = 0; c < ctrs.length; c += 1) {
        const d = (px - ctrs[c][0]) ** 2 + (py - ctrs[c][1]) ** 2;
        if (d < bestDist) {
          bestDist = d;
          bestIdx = c;
        }
      }
      inertia += bestDist;
      return bestIdx;
    });
    return { asgn, inertia };
  };

  const initRes = computeAssignments(centers);
  assignments = initRes.asgn;

  const frames: ClusterFrame[] = [
    {
      iteration: 0,
      phase: 'init',
      centers: centers.map((c) => [c[0], c[1]]),
      assignments: new Array<number>(points.length).fill(-1),
      metric: initRes.inertia,
    },
  ];

  for (let iter = 1; iter <= maxIter; iter += 1) {
    // Step 1: Assign
    const assignStep = computeAssignments(centers);
    const changed =
      iter === 1 || assignStep.asgn.some((a, idx) => a !== assignments[idx]);
    assignments = assignStep.asgn;

    frames.push({
      iteration: iter,
      phase: 'assign',
      centers: centers.map((c) => [c[0], c[1]]),
      assignments: [...assignments],
      metric: assignStep.inertia,
    });

    // Step 2: Update centroids
    const nextCenters: Array<[number, number]> = centers.map((c) => [c[0], c[1]]);
    for (let c = 0; c < k; c += 1) {
      let sx = 0;
      let sy = 0;
      let cnt = 0;
      for (let i = 0; i < points.length; i += 1) {
        if (assignments[i] === c) {
          sx += points[i][0];
          sy += points[i][1];
          cnt += 1;
        }
      }
      if (cnt > 0) {
        nextCenters[c] = [sx / cnt, sy / cnt];
      }
    }

    let moved = 0;
    for (let c = 0; c < k; c += 1) {
      moved += Math.hypot(nextCenters[c][0] - centers[c][0], nextCenters[c][1] - centers[c][1]);
    }
    centers = nextCenters;

    let newInertia = 0;
    for (let i = 0; i < points.length; i += 1) {
      const c = assignments[i];
      newInertia += (points[i][0] - centers[c][0]) ** 2 + (points[i][1] - centers[c][1]) ** 2;
    }

    frames.push({
      iteration: iter,
      phase: 'update',
      centers: centers.map((c) => [c[0], c[1]]),
      assignments: [...assignments],
      metric: newInertia,
    });

    if (!changed && moved < 1e-4) break;
  }

  return frames;
}

function gaussian2DPdf(
  x: number,
  y: number,
  mu: [number, number],
  cov: [[number, number], [number, number]]
): number {
  const dx = x - mu[0];
  const dy = y - mu[1];
  const a = cov[0][0];
  const b = cov[0][1];
  const d = cov[1][1];
  const det = Math.max(1e-6, a * d - b * b);
  const quad = (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det;
  return Math.exp(-0.5 * quad) / (2 * Math.PI * Math.sqrt(det));
}

export function runGmmEmHistory(params: {
  points: Array<[number, number]>;
  k: number;
  seed: number;
  init?: 'random' | 'kmeans++';
  maxIter?: number;
}): ClusterFrame[] {
  const { points, seed, init = 'random', maxIter = 20 } = params;
  const k = Math.max(1, Math.min(points.length, Math.round(params.k)));
  const n = points.length;
  const rng = createSeededRng(seed + 131);

  let means = pickInitialCenters(points, k, init, rng);
  let covs: Array<[[number, number], [number, number]]> = Array.from({ length: k }, () => [
    [0.8, 0],
    [0, 0.8],
  ]);
  let weights = new Array<number>(k).fill(1 / k);

  const buildEllipses = (
    ms: Array<[number, number]>,
    cs: Array<[[number, number], [number, number]]>
  ) =>
    ms.map((mu, idx) => ({
      k1: normal2DEllipsePoints({ mu, cov: cs[idx] }, 1, 48),
      k2: normal2DEllipsePoints({ mu, cov: cs[idx] }, 2, 48),
    }));

  const eStep = () => {
    const resp: number[][] = [];
    const hard: number[] = [];
    let ll = 0;

    for (let i = 0; i < n; i += 1) {
      const [px, py] = points[i];
      const probs = new Array<number>(k);
      let sum = 0;
      for (let c = 0; c < k; c += 1) {
        const val = Math.max(1e-30, weights[c] * gaussian2DPdf(px, py, means[c], covs[c]));
        probs[c] = val;
        sum += val;
      }
      ll += Math.log(Math.max(1e-30, sum));
      let bestC = 0;
      let bestP = -1;
      for (let c = 0; c < k; c += 1) {
        probs[c] /= sum;
        if (probs[c] > bestP) {
          bestP = probs[c];
          bestC = c;
        }
      }
      resp.push(probs);
      hard.push(bestC);
    }

    return { resp, hard, ll };
  };

  const initE = eStep();
  const frames: ClusterFrame[] = [
    {
      iteration: 0,
      phase: 'init',
      centers: means.map((m) => [m[0], m[1]]),
      assignments: new Array<number>(n).fill(-1),
      ellipses: buildEllipses(means, covs),
      metric: initE.ll,
    },
  ];

  let prevLL = -Infinity;

  for (let iter = 1; iter <= maxIter; iter += 1) {
    // E-step (assign soft responsibilities)
    const { resp, hard, ll } = eStep();
    frames.push({
      iteration: iter,
      phase: 'assign',
      centers: means.map((m) => [m[0], m[1]]),
      assignments: hard,
      responsibilities: resp,
      ellipses: buildEllipses(means, covs),
      metric: ll,
    });

    // M-step (update weights, means, covariances)
    const nextMeans: Array<[number, number]> = [];
    const nextCovs: Array<[[number, number], [number, number]]> = [];
    const nextWeights: number[] = [];

    for (let c = 0; c < k; c += 1) {
      let nk = 0;
      let mx = 0;
      let my = 0;
      for (let i = 0; i < n; i += 1) {
        const r = resp[i][c];
        nk += r;
        mx += r * points[i][0];
        my += r * points[i][1];
      }
      if (nk < 1e-4) {
        nextMeans.push(means[c]);
        nextCovs.push(covs[c]);
        nextWeights.push(1e-3);
        continue;
      }
      mx /= nk;
      my /= nk;

      let sxx = 0;
      let sxy = 0;
      let syy = 0;
      for (let i = 0; i < n; i += 1) {
        const r = resp[i][c];
        const dx = points[i][0] - mx;
        const dy = points[i][1] - my;
        sxx += r * dx * dx;
        sxy += r * dx * dy;
        syy += r * dy * dy;
      }
      // Covariance floor keeps ellipses non-singular
      const reg = 0.04;
      nextMeans.push([mx, my]);
      nextCovs.push([
        [sxx / nk + reg, sxy / nk],
        [sxy / nk, syy / nk + reg],
      ]);
      nextWeights.push(nk / n);
    }

    const wSum = nextWeights.reduce((a, b) => a + b, 0) || 1;
    weights = nextWeights.map((w) => w / wSum);
    means = nextMeans;
    covs = nextCovs;

    const afterM = eStep();
    frames.push({
      iteration: iter,
      phase: 'update',
      centers: means.map((m) => [m[0], m[1]]),
      assignments: afterM.hard,
      responsibilities: afterM.resp,
      ellipses: buildEllipses(means, covs),
      metric: afterM.ll,
    });

    if (Math.abs(afterM.ll - prevLL) < 1e-3 && iter > 2) break;
    prevLL = afterM.ll;
  }

  return frames;
}
