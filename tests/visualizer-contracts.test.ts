import { describe, it, expect } from 'vitest';
import { BlockSchema, VISUALIZER_DATA_SCHEMAS } from '@/content/validation';
import { VISUALIZER_LENSES } from '@/content/registry-keys';

describe('Visualizer contract schemas (C0.5)', () => {
  it('defines a Zod schema for every registered visualizer lens', () => {
    for (const lens of VISUALIZER_LENSES) {
      expect(VISUALIZER_DATA_SCHEMAS[lens]).toBeDefined();
    }
  });

  it('accepts geometry polygons, segments, circles, and non-square range', () => {
    const res = BlockSchema.safeParse({
      id: 'geo-unit-balls',
      type: 'visualizer',
      title: 'Unit Balls',
      data: {
        lens: 'geometry',
        visualizerData: {
          range: { x: [-2, 3], y: [-2, 2] },
          polygons: [
            {
              points: [
                [1, 0],
                [0, 1],
                [-1, 0],
                [0, -1],
              ],
              color: '#7B287D',
              fill: 'rgba(123, 40, 125, 0.12)',
              label: 'L1',
            },
          ],
          segments: [
            { from: [0, 0], to: [2, 1], color: '#330C2F', dashed: true, label: 'seg' },
          ],
          circles: [{ center: [0, 0], radius: 1, color: '#330C2F', dashed: true }],
        },
      },
    });
    expect(res.success).toBe(true);
  });

  it('rejects malformed visualizerData for each lens', () => {
    const badGeometry = BlockSchema.safeParse({
      id: 'bad-geo',
      type: 'visualizer',
      data: {
        lens: 'geometry',
        visualizerData: { circles: [{ center: [0, 0], radius: -2 }] },
      },
    });
    expect(badGeometry.success).toBe(false);

    const badGrid = BlockSchema.safeParse({
      id: 'bad-grid',
      type: 'visualizer',
      data: { lens: 'grid', visualizerData: { rows: 0, cols: 2, cells: [] } },
    });
    expect(badGrid.success).toBe(false);

    const badSimulator = BlockSchema.safeParse({
      id: 'bad-sim',
      type: 'visualizer',
      data: { lens: 'simulator', visualizerData: { lens: 'geometry', frames: [] } },
    });
    expect(badSimulator.success).toBe(false);

    const badLoss = BlockSchema.safeParse({
      id: 'bad-loss',
      type: 'visualizer',
      data: { lens: 'loss', visualizerData: { labels: ['e1'], trainLoss: 'nope' } },
    });
    expect(badLoss.success).toBe(false);
  });
});
