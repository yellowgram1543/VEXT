import { describe, expect, it } from 'vitest';
import {
  getModuleCode,
  getModulePart,
  getModulePartOrder,
  groupModulesByPart,
} from '@/lib/curriculum-parts';

describe('curriculum-parts', () => {
  it('maps the modules of Parts A to F to their true codes', () => {
    expect(getModuleCode({ _id: 'linear-algebra', order: 1 })).toBe('A1');
    expect(getModuleCode({ _id: 'optimization', order: 6 })).toBe('A6');
    expect(getModuleCode({ _id: 'ml-foundations', order: 7 })).toBe('B1');
    expect(getModuleCode({ _id: 'linear-models', order: 8 })).toBe('B2');
    expect(getModuleCode({ _id: 'classification', order: 9 })).toBe('B3');
    expect(getModuleCode({ _id: 'neural-networks', order: 13 })).toBe('C1');
    expect(getModuleCode({ _id: 'applied-ml', order: 14 })).toBe('B7');
    expect(getModulePart({ _id: 'applied-ml', order: 14 })).toBe('B');
    expect(getModuleCode({ _id: 'math-for-ai', order: 7 })).toBe('A7');
    expect(getModuleCode({ _id: 'text-and-words', order: 18 })).toBe('D1');
    expect(getModuleCode({ _id: 'conversation', order: 22 })).toBe('D5');
    expect(getModuleCode({ _id: 'transformer-core', order: 23 })).toBe('E1');
    expect(getModuleCode({ _id: 'rl-electives', order: 29 })).toBe('F4');
    expect(getModuleCode({ _id: 'test-lab', order: 999, devOnly: true })).toBe('DEV');
  });

  it('prefers explicit part and code from config when provided', () => {
    const mod = { _id: 'custom-mod', order: 10, part: 'C' as const, code: 'C2' };
    expect(getModulePart(mod)).toBe('C');
    expect(getModuleCode(mod)).toBe('C2');
    expect(getModulePartOrder(mod)).toBe(2);
  });

  it('reads the order from the code for Parts E and F', () => {
    expect(getModulePartOrder({ _id: 'new-mod', order: 25, part: 'E', code: 'E3' })).toBe(3);
    expect(getModulePartOrder({ _id: 'new-mod', order: 27, part: 'F', code: 'F2' })).toBe(2);
  });

  it('returns part-relative chapter order for Part B modules', () => {
    expect(getModulePartOrder({ _id: 'ml-foundations', order: 7 })).toBe(1);
    expect(getModulePartOrder({ _id: 'linear-models', order: 8 })).toBe(2);
    expect(getModulePartOrder({ _id: 'classification', order: 9 })).toBe(3);
  });

  it('puts Parts D, E and F after Part C', () => {
    const groups = groupModulesByPart([
      { _id: 'rl-foundations', order: 26 },
      { _id: 'transformer-core', order: 23 },
      { _id: 'text-and-words', order: 18 },
      { _id: 'pytorch-practice', order: 17 },
    ]);
    expect(groups.map((g) => g.part.title)).toEqual([
      'Deep Learning Foundations',
      'Language',
      'Transformers',
      'Reinforcement Learning',
    ]);
  });

  it('groups modules into ordered Part blocks and omits empty parts', () => {
    const groups = groupModulesByPart([
      { _id: 'linear-algebra', order: 1 },
      { _id: 'ml-foundations', order: 7 },
      { _id: 'linear-models', order: 8 },
      { _id: 'neural-networks', order: 13 },
    ]);

    expect(groups.map((g) => g.part.id)).toEqual(['A', 'B', 'C']);
    expect(groups[0].modules.map((m) => m._id)).toEqual(['linear-algebra']);
    expect(groups[1].modules.map((m) => m._id)).toEqual(['ml-foundations', 'linear-models']);
    expect(groups[2].modules.map((m) => m._id)).toEqual(['neural-networks']);
  });
});
