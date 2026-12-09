import { describe, it, expect } from 'vitest';
import {
  computeRealEigen2x2,
  buildTaylorDerivatives,
  evalTaylorAt,
  buildGradient2D,
  safeEvalNumber,
} from '@/lib/safe-math';
import { evaluateComputationGraph } from '@/lib/computation-graph';
import { BlockSchema } from '@/content/validation';

describe('Tier 2 math & autograd engines (V4-V7)', () => {
  it('V4: computes real eigenvalues/eigenvectors and detects rotations with complex eigenvalues', () => {
    const sym = computeRealEigen2x2([
      [2, 1],
      [1, 2],
    ]);
    expect(sym.hasReal).toBe(true);
    expect(sym.pairs.map((p) => Number(p.lambda.toFixed(4)))).toEqual([3, 1]);

    const rot = computeRealEigen2x2([
      [0, -1],
      [1, 0],
    ]);
    expect(rot.hasReal).toBe(false);
    expect(rot.pairs).toEqual([]);
  });

  it('V5: computes Taylor polynomials accurately via mathjs derivative', () => {
    const derivs = buildTaylorDerivatives('sin(x)', 5);
    expect(derivs).toHaveLength(6);
    const approx = evalTaylorAt(derivs, 5, 0, 0.5, {});
    expect(approx).not.toBeNull();
    expect(Math.abs(approx! - Math.sin(0.5))).toBeLessThan(1e-5);
  });

  it('V6: evaluates exact 2D gradient partials', () => {
    const g = buildGradient2D('x^2 + 3*y^2');
    expect(safeEvalNumber(g.f, { x: 1.5, y: 1 })).toBeCloseTo(5.25, 6);
    expect(safeEvalNumber(g.dfdx, { x: 1.5, y: 1 })).toBeCloseTo(3, 6);
    expect(safeEvalNumber(g.dfdy, { x: 1.5, y: 1 })).toBeCloseTo(6, 6);
  });

  it('V7: runs forward and reverse-mode backprop on out = sin(x*y) + x', () => {
    const res = evaluateComputationGraph([
      { id: 'x', op: 'input', value: 2 },
      { id: 'y', op: 'input', value: 3 },
      { id: 'm', op: 'mul', inputs: ['x', 'y'] },
      { id: 's', op: 'sin', inputs: ['m'] },
      { id: 'out', op: 'add', inputs: ['s', 'x'] },
    ]);

    expect(res.nodes.m.value).toBeCloseTo(6, 6);
    expect(res.nodes.s.value).toBeCloseTo(Math.sin(6), 6);
    expect(res.nodes.out.value).toBeCloseTo(Math.sin(6) + 2, 6);

    // d(out)/dx = cos(x*y)*y + 1; d(out)/dy = cos(x*y)*x
    expect(res.nodes.out.grad).toBeCloseTo(1, 6);
    expect(res.nodes.x.grad).toBeCloseTo(Math.cos(6) * 3 + 1, 6);
    expect(res.nodes.y.grad).toBeCloseTo(Math.cos(6) * 2, 6);
  });

  it('validates V4-V7 blocks against BlockSchema', () => {
    const blocks = [
      {
        id: 'v4',
        type: 'visualizer',
        data: {
          lens: 'eigen-explorer',
          visualizerData: { matrix: [[2, 1], [1, 2]], editable: true, showEigenvectors: 'on-request' },
        },
      },
      {
        id: 'v5',
        type: 'visualizer',
        data: {
          lens: 'function-plot',
          visualizerData: {
            x: { min: -3, max: 3, label: 'x' },
            y: { min: -2, max: 10, label: 'f(x)' },
            params: [{ name: 'a', min: -3, max: 3, step: 0.1, value: 1, label: 'a' }],
            functions: [
              { expr: 'x^2', label: '$f(x) = x^2$', color: '#7B287D' },
              { expr: '2*a*(x - a) + a^2', label: 'tangent at $a$', color: '#E07A5F', dashed: true },
            ],
            points: [{ x: 'a', y: 'a^2', label: '$(a, a^2)$' }],
          },
        },
      },
      {
        id: 'v6',
        type: 'visualizer',
        data: {
          lens: 'gradient-field',
          visualizerData: {
            expr: 'x^2 + 3*y^2',
            range: { x: [-3, 3], y: [-3, 3] },
            show: ['contours', 'arrows'],
            probe: { x: 1.5, y: 1, draggable: true },
          },
        },
      },
      {
        id: 'v7',
        type: 'visualizer',
        data: {
          lens: 'computation-graph',
          visualizerData: {
            nodes: [
              { id: 'x', op: 'input', value: 2 },
              { id: 'y', op: 'input', value: 3 },
              { id: 'm', op: 'mul', inputs: ['x', 'y'] },
              { id: 's', op: 'sin', inputs: ['m'] },
              { id: 'out', op: 'add', inputs: ['s', 'x'] },
            ],
            mode: 'forward-then-backward',
          },
        },
      },
    ];

    for (const blk of blocks) {
      const parsed = BlockSchema.safeParse(blk);
      expect(parsed.success, `Failed ${blk.id}`).toBe(true);
    }
  });
});
