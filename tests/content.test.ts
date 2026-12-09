import { describe, it, expect } from 'vitest';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { ChapterSchema, formatZodErrors } from '../src/content/validation';
import { validateAllContent } from '../src/content/validate-all';

const TEST_LAB_FILE = path.join(
  __dirname,
  '../src/content/modules/test-lab/chapters/00-pipeline-test.json'
);

function loadTestLabClone() {
  return JSON.parse(fs.readFileSync(TEST_LAB_FILE, 'utf8'));
}

describe('strict content validation (T3)', () => {
  it('validates all non-allowlisted modules and chapters with zero errors', () => {
    const report = validateAllContent();
    expect(report.checkedModules).toBeGreaterThanOrEqual(3);
    expect(report.errors).toEqual([]);
  });

  it('rejects an out-of-range MCQ correctAnswer with a clear field path', () => {
    const broken = loadTestLabClone();
    broken.stages.quiz.questions[0].correctAnswer = 9;

    const result = ChapterSchema.safeParse(broken);
    expect(result.success).toBe(false);
    if (!result.success) {
      const formatted = formatZodErrors(result.error);
      expect(formatted.some((msg) => msg.includes('stages.quiz.questions.0.correctAnswer'))).toBe(true);
    }
  });

  it('rejects an unknown block type with a clear field path', () => {
    const broken = loadTestLabClone();
    broken.stages.understand.blocks[0].type = 'txt';

    const result = ChapterSchema.safeParse(broken);
    expect(result.success).toBe(false);
    if (!result.success) {
      const formatted = formatZodErrors(result.error);
      expect(formatted.some((msg) => msg.includes('stages.understand.blocks.0.type'))).toBe(true);
    }
  });

  it('rejects an unknown visualizer lens', () => {
    const broken = loadTestLabClone();
    const vizBlock = broken.stages.understand.blocks.find(
      (b: { type: string }) => b.type === 'visualizer'
    );
    vizBlock.data.lens = 'hologram';

    const result = ChapterSchema.safeParse(broken);
    expect(result.success).toBe(false);
    if (!result.success) {
      const formatted = formatZodErrors(result.error);
      expect(formatted.some((msg) => msg.includes('data.lens'))).toBe(true);
    }
  });

  it('rejects duplicate ids across a chapter', () => {
    const broken = loadTestLabClone();
    broken.stages.quiz.questions[0].id = broken.stages.understand.blocks[0].id;

    const result = ChapterSchema.safeParse(broken);
    expect(result.success).toBe(false);
    if (!result.success) {
      const formatted = formatZodErrors(result.error);
      expect(formatted.some((msg) => msg.includes('Duplicate id'))).toBe(true);
    }
  });

  it('validates ordering permutations strictly', () => {
    const broken = loadTestLabClone();
    broken.stages.quiz.questions.push({
      id: 't-q-order',
      type: 'ordering',
      question: 'Order these',
      items: ['A', 'B', 'C'],
      correctAnswer: [0, 0, 2],
      explanation: 'Must be a permutation',
    });

    const result = ChapterSchema.safeParse(broken);
    expect(result.success).toBe(false);
    if (!result.success) {
      const formatted = formatZodErrors(result.error);
      expect(formatted.some((msg) => msg.includes('permutation'))).toBe(true);
    }
  });

  it('rejects unreferenced chapter JSON files in a module chapters directory (T4)', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'vext-content-check-'));
    try {
      const modDir = path.join(tmpRoot, 'sample');
      const chaptersDir = path.join(modDir, 'chapters');
      fs.mkdirSync(chaptersDir, { recursive: true });
      fs.writeFileSync(
        path.join(modDir, 'config.json'),
        JSON.stringify({
          id: 'sample',
          slug: 'sample',
          order: 1,
          title: 'Sample',
          chapters: [],
        })
      );
      fs.writeFileSync(path.join(chaptersDir, '99-orphan.json'), '{}');

      const report = validateAllContent({ root: tmpRoot, knownBad: new Set() });
      expect(
        report.errors.some(
          (e) => e.file === 'sample/chapters/99-orphan.json' && e.message.includes('Unreferenced')
        )
      ).toBe(true);
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });
});
