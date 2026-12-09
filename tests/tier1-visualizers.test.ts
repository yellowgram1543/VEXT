import { describe, it, expect } from 'vitest';
import {
  toFractionMatrix,
  applyRowOp,
  formatFraction,
  analyzeEchelon,
} from '@/lib/row-reduction';
import { BlockSchema } from '@/content/validation';

describe('V2 row-reduction exact rational engine', () => {
  it('reduces an augmented 3x4 system to RREF with exact fractions and detects REF/RREF', () => {
    let m = toFractionMatrix([
      [2, 1, -1, 8],
      [-3, -1, 2, -11],
      [-2, 1, 2, -3],
    ]);

    // Scale R1 by 1/2 -> [1, 1/2, -1/2, 4]
    m = applyRowOp(m, { op: 'scale', row: 0, factor: '1/2' });
    expect(m[0].map(formatFraction)).toEqual(['1', '1/2', '-1/2', '4']);

    // Eliminate column 0 in R2, R3
    m = applyRowOp(m, { op: 'add', target: 1, source: 0, factor: '3' });
    m = applyRowOp(m, { op: 'add', target: 2, source: 0, factor: '2' });
    expect(m[1].map(formatFraction)).toEqual(['0', '1/2', '1/2', '1']);
    expect(m[2].map(formatFraction)).toEqual(['0', '2', '1', '5']);

    // Scale R2 by 2 -> [0, 1, 1, 2]
    m = applyRowOp(m, { op: 'scale', row: 1, factor: '2' });
    // Eliminate col 1 in R3 -> [0, 0, -1, 1]
    m = applyRowOp(m, { op: 'add', target: 2, source: 1, factor: '-2' });
    expect(analyzeEchelon(m, true).isREF).toBe(true);
    expect(analyzeEchelon(m, true).isRREF).toBe(false);

    // Finish to RREF: solution x=2, y=3, z=-1
    m = applyRowOp(m, { op: 'scale', row: 2, factor: '-1' });
    m = applyRowOp(m, { op: 'add', target: 1, source: 2, factor: '-1' });
    m = applyRowOp(m, { op: 'add', target: 0, source: 2, factor: '1/2' });
    m = applyRowOp(m, { op: 'add', target: 0, source: 1, factor: '-1/2' });

    expect(m.map((row) => row.map(formatFraction))).toEqual([
      ['1', '0', '0', '2'],
      ['0', '1', '0', '3'],
      ['0', '0', '1', '-1'],
    ]);
    const info = analyzeEchelon(m, true);
    expect(info.isREF).toBe(true);
    expect(info.isRREF).toBe(true);
    expect(info.pivots).toHaveLength(3);
  });
});

describe('V1-V3 visualizer Zod schemas', () => {
  it('validates matrix-transform, row-reduction, and unit-ball visualizer blocks', () => {
    const v1 = BlockSchema.safeParse({
      id: 'v1',
      type: 'visualizer',
      data: {
        lens: 'matrix-transform',
        visualizerData: {
          matrix: [
            [1, 1],
            [0, 1],
          ],
          editable: true,
          show: ['grid', 'basis', 'unit-square', 'determinant'],
          vectors: [{ x: 1, y: 2, label: 'v', color: '#7B287D' }],
          animate: true,
          presets: [{ label: 'Shear', matrix: [[1, 1], [0, 1]] }],
        },
      },
    });
    expect(v1.success).toBe(true);

    const v2 = BlockSchema.safeParse({
      id: 'v2',
      type: 'visualizer',
      data: {
        lens: 'row-reduction',
        visualizerData: {
          matrix: [
            [2, 1, -1, 8],
            [-3, -1, 2, -11],
          ],
          augmented: true,
          mode: 'guided',
          steps: [{ op: 'scale', row: 0, factor: '1/2' }],
        },
      },
    });
    expect(v2.success).toBe(true);

    const v3 = BlockSchema.safeParse({
      id: 'v3',
      type: 'visualizer',
      data: {
        lens: 'unit-ball',
        visualizerData: {
          norms: ['1', '2', 'inf'],
          pSlider: true,
          vector: { x: 0.6, y: 0.8, draggable: true },
          showContours: false,
        },
      },
    });
    expect(v3.success).toBe(true);
  });
});
