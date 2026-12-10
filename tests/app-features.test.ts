import { describe, it, expect, beforeEach } from 'vitest';
import { prisma } from '@/lib/prisma';
import {
  computeNextReviewSchedule,
  scheduleReviewItem,
  getDueReviewItems,
  gradeReviewSubmission,
} from '@/lib/review-queue';
import { parseRichInlines } from '@/lib/rich-text-parser';
import { buildSkillTree } from '@/lib/skill-tree';
import { buildChapterOutline } from '@/lib/chapter-outline';
import { buildSearchDocuments } from '@/lib/search-index';
import { getCompletedGlossary, getCompletedFormulasByModule } from '@/lib/study-library';
import { getUserMistakesGrouped } from '@/lib/mistakes';
import type { LoadedModule } from '@/lib/content-loader';

const TEST_USER = 'f1-f7-test-user';

describe('F1: Spaced-repetition review queue (SM-2-lite)', () => {
  beforeEach(async () => {
    await prisma.user.upsert({
      where: { id: TEST_USER },
      create: { id: TEST_USER, name: 'Test User' },
      update: {},
    });
    await prisma.reviewItem.deleteMany({ where: { userId: TEST_USER } });
    await prisma.submission.deleteMany({ where: { userId: TEST_USER } });
  });

  it('advances intervals 1 -> 3 -> 7 -> 16 -> 35 on correct and resets to 1 on wrong', () => {
    const now = new Date('2026-12-10T00:00:00Z');
    expect(computeNextReviewSchedule(0, 2.5, true, now).interval).toBe(1);
    expect(computeNextReviewSchedule(1, 2.5, true, now).interval).toBe(3);
    expect(computeNextReviewSchedule(3, 2.5, true, now).interval).toBe(7);
    expect(computeNextReviewSchedule(7, 2.5, true, now).interval).toBe(16);
    expect(computeNextReviewSchedule(16, 2.5, true, now).interval).toBe(35);
    expect(computeNextReviewSchedule(35, 2.5, true, now).interval).toBe(35);
    expect(computeNextReviewSchedule(16, 2.5, false, now).interval).toBe(1);
  });

  it('schedules, hydrates without leaking answers, and grades review items', async () => {
    await scheduleReviewItem({
      userId: TEST_USER,
      chapterId: 'test-pipeline',
      itemId: 't-q1',
      kind: 'quiz',
    });

    const due = await getDueReviewItems(TEST_USER);
    expect(due.length).toBe(1);
    expect(due[0].quizQuestion).toBeDefined();
    expect((due[0].quizQuestion as unknown as Record<string, unknown>).correctAnswer).toBeUndefined();

    const wrong = await gradeReviewSubmission({
      userId: TEST_USER,
      reviewId: due[0].id,
      value: 99,
    });
    expect(wrong?.correct).toBe(false);
    expect(wrong?.nextIntervalDays).toBe(1);
  });
});

describe('F2: Glossary [[term]] parser & completed-chapter library', () => {
  it('parses [[term]] tokens into glossary-term AST nodes', () => {
    const nodes = parseRichInlines('The [[Euclidean norm]] measures length.');
    expect(nodes).toEqual([
      { type: 'text', text: 'The ' },
      { type: 'glossary-term', term: 'Euclidean norm' },
      { type: 'text', text: ' measures length.' },
    ]);
  });

  it('collects formulas from completed chapters grouped by module', () => {
    const empty = getCompletedFormulasByModule(new Set());
    expect(empty.length).toBe(0);

    const unlocked = getCompletedFormulasByModule(new Set(['ag-norms']));
    expect(unlocked.length).toBe(1);
    expect(unlocked[0].formulas.length).toBeGreaterThan(0);

    expect(getCompletedGlossary(new Set()).length).toBe(0);
  });
});

describe('F4: Skill tree DAG layout and status', () => {
  it('computes locked / available / in-progress / done statuses from prerequisites', () => {
    const mods: LoadedModule[] = [
      {
        id: 'm1',
        slug: { current: 'm1' },
        _id: 'm1',
        dirName: 'm1',
        order: 1,
        title: 'Linear Algebra',
        chapters: [{ id: 'c1', _id: 'c1', slug: { current: 'c1' }, title: 'Ch1' }],
      },
      {
        id: 'm2',
        slug: { current: 'm2' },
        _id: 'm2',
        dirName: 'm2',
        order: 2,
        title: 'Analytic Geometry',
        prerequisites: ['m1'],
        chapters: [{ id: 'c2', _id: 'c2', slug: { current: 'c2' }, title: 'Ch2' }],
      },
    ];

    const initial = buildSkillTree(mods, new Set(), new Set());
    expect(initial.nodes.find((n) => n.id === 'm1')?.status).toBe('available');
    expect(initial.nodes.find((n) => n.id === 'm2')?.status).toBe('locked');
    expect(initial.edges).toEqual([{ from: 'm1', to: 'm2' }]);

    const afterM1 = buildSkillTree(mods, new Set(['c1']), new Set(['c1']));
    expect(afterM1.nodes.find((n) => n.id === 'm1')?.status).toBe('done');
    expect(afterM1.nodes.find((n) => n.id === 'm2')?.status).toBe('available');
    expect(afterM1.nodes.find((n) => n.id === 'm2')?.layer).toBe(1);
  });
});

describe('F5: Mistake log grouping', () => {
  it('groups failed submissions by mastery dimension with chapter anchor links', async () => {
    await prisma.submission.create({
      data: {
        userId: TEST_USER,
        topicId: 'test-pipeline',
        stage: 'TEST',
        content: JSON.stringify({ kind: 'quiz', questionId: 't-q1', value: 2 }),
        result: 'Incorrect',
        success: false,
      },
    });

    const res = await getUserMistakesGrouped(TEST_USER);
    expect(res.total).toBeGreaterThanOrEqual(1);
    const all = Object.values(res.groups).flat();
    const item = all.find((x) => x.itemId === 't-q1');
    expect(item).toBeDefined();
    expect(item?.href).toContain('/chapters/00-pipeline-test#t-q1');
  });
});

describe('F6 & F7: Chapter outline & MiniSearch documents', () => {
  it('extracts block titles & callout labels and computes reading time', () => {
    const outline = buildChapterOutline([
      { id: 'b1', type: 'text', title: 'Intro', content: 'Hello world '.repeat(100) },
      { id: 'b2', type: 'callout', data: { label: 'Key Theorem', body: 'Short proof' } },
      { id: 'b3', type: 'visualizer', title: 'Unit Ball', data: { lens: 'unit-ball' } },
    ]);
    expect(outline.items.map((i) => i.id)).toEqual(['b1', 'b2', 'b3']);
    expect(outline.items[1].label).toBe('Key Theorem');
    expect(outline.totalMinutes).toBeGreaterThanOrEqual(2);
  });

  it('builds search index documents across chapters, blocks, and summary points', () => {
    const docs = buildSearchDocuments();
    expect(docs.some((d) => d.kind === 'chapter')).toBe(true);
    expect(docs.some((d) => d.kind === 'block')).toBe(true);
    expect(docs.some((d) => d.kind === 'summary')).toBe(true);
  });
});
