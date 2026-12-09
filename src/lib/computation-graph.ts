/**
 * Pure deterministic reverse-mode autodiff & layout engine for V7 `computation-graph`.
 */

export const COMP_GRAPH_OPS = [
  'input',
  'add',
  'sub',
  'mul',
  'div',
  'pow',
  'exp',
  'log',
  'sin',
  'cos',
  'relu',
  'sigmoid',
  'tanh',
  'square',
] as const;

export type CompGraphOp = (typeof COMP_GRAPH_OPS)[number];

export interface CompGraphNodeSpec {
  id: string;
  op: CompGraphOp;
  value?: number;
  inputs?: string[];
  label?: string;
}

export interface EvaluatedEdge {
  from: string;
  to: string;
  localGrad: number;
}

export interface EvaluatedNode {
  id: string;
  op: CompGraphOp;
  label: string;
  inputs: string[];
  depth: number;
  value: number;
  grad: number;
}

export interface CompGraphEvaluation {
  order: string[];
  nodes: Record<string, EvaluatedNode>;
  edges: EvaluatedEdge[];
}

function opForwardAndLocalGrads(
  op: CompGraphOp,
  inVals: number[],
  fallbackValue: number
): { value: number; localGrads: number[] } {
  const a = inVals[0] ?? 0;
  const b = inVals[1] ?? 0;

  switch (op) {
    case 'input':
      return { value: fallbackValue, localGrads: [] };
    case 'add':
      return {
        value: inVals.reduce((acc, v) => acc + v, 0),
        localGrads: inVals.map(() => 1),
      };
    case 'sub':
      return { value: a - b, localGrads: [1, -1] };
    case 'mul': {
      const prod = inVals.reduce((acc, v) => acc * v, 1);
      return {
        value: prod,
        localGrads: inVals.map((_, idx) =>
          inVals.reduce((acc, v, j) => (j === idx ? acc : acc * v), 1)
        ),
      };
    }
    case 'div': {
      const safeB = Math.abs(b) < 1e-12 ? 1e-12 : b;
      return { value: a / safeB, localGrads: [1 / safeB, -a / (safeB * safeB)] };
    }
    case 'pow': {
      const val = Math.pow(a, b);
      const dA = b * Math.pow(a, b - 1);
      const dB = a > 0 ? val * Math.log(a) : 0;
      return { value: val, localGrads: [dA, dB] };
    }
    case 'exp': {
      const e = Math.exp(a);
      return { value: e, localGrads: [e] };
    }
    case 'log': {
      const safeA = Math.max(1e-12, a);
      return { value: Math.log(safeA), localGrads: [1 / safeA] };
    }
    case 'sin':
      return { value: Math.sin(a), localGrads: [Math.cos(a)] };
    case 'cos':
      return { value: Math.cos(a), localGrads: [-Math.sin(a)] };
    case 'relu':
      return { value: a > 0 ? a : 0, localGrads: [a > 0 ? 1 : 0] };
    case 'sigmoid': {
      const s = 1 / (1 + Math.exp(-a));
      return { value: s, localGrads: [s * (1 - s)] };
    }
    case 'tanh': {
      const t = Math.tanh(a);
      return { value: t, localGrads: [1 - t * t] };
    }
    case 'square':
      return { value: a * a, localGrads: [2 * a] };
  }
}

export function evaluateComputationGraph(
  specs: CompGraphNodeSpec[],
  inputOverrides: Record<string, number> = {}
): CompGraphEvaluation {
  const byId = new Map<string, CompGraphNodeSpec>();
  for (const s of specs) byId.set(s.id, s);

  // Topological sort + depth calculation (left to right)
  const visited = new Set<string>();
  const visiting = new Set<string>();
  const order: string[] = [];
  const depthMap = new Map<string, number>();

  const dfs = (id: string): number => {
    if (visited.has(id)) return depthMap.get(id) ?? 0;
    if (visiting.has(id)) return 0; // guard against malformed cycle
    visiting.add(id);

    const spec = byId.get(id);
    const ins = spec?.inputs ?? [];
    let maxParentDepth = -1;
    for (const parentId of ins) {
      if (byId.has(parentId)) {
        maxParentDepth = Math.max(maxParentDepth, dfs(parentId));
      }
    }
    const depth = maxParentDepth + 1;
    visiting.delete(id);
    visited.add(id);
    depthMap.set(id, depth);
    order.push(id);
    return depth;
  };

  for (const s of specs) dfs(s.id);

  // Forward pass
  const nodes: Record<string, EvaluatedNode> = {};
  const edgeLocalGrads: EvaluatedEdge[] = [];

  for (const id of order) {
    const spec = byId.get(id)!;
    const inputs = spec.inputs ?? [];
    const inVals = inputs.map((pid) => nodes[pid]?.value ?? 0);
    const initVal =
      spec.op === 'input' && inputOverrides[id] !== undefined
        ? inputOverrides[id]
        : (spec.value ?? 0);
    const { value, localGrads } = opForwardAndLocalGrads(spec.op, inVals, initVal);

    nodes[id] = {
      id,
      op: spec.op,
      label: spec.label || (spec.op === 'input' ? id : spec.op),
      inputs,
      depth: depthMap.get(id) ?? 0,
      value,
      grad: 0,
    };

    inputs.forEach((parentId, i) => {
      edgeLocalGrads.push({
        from: parentId,
        to: id,
        localGrad: localGrads[i] ?? 0,
      });
    });
  }

  // Backward pass from final node in topological order
  if (order.length > 0) {
    const outputId = order[order.length - 1];
    nodes[outputId].grad = 1;

    for (let i = order.length - 1; i >= 0; i -= 1) {
      const id = order[i];
      const outGrad = nodes[id].grad;
      const incoming = edgeLocalGrads.filter((e) => e.to === id);
      for (const edge of incoming) {
        if (nodes[edge.from]) {
          nodes[edge.from].grad += outGrad * edge.localGrad;
        }
      }
    }
  }

  return { order, nodes, edges: edgeLocalGrads };
}
