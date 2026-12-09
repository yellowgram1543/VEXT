import { describe, it, expect, afterEach } from 'vitest';
import { getPrerequisiteChapter, isChapterLocked } from '../src/lib/progress-utils';

const MODULES = [
  {
    chapters: [
      { _id: 'la-systems', title: 'Systems of Linear Equations', slug: { current: '01-systems-of-equations' } },
      { _id: 'la-matrices', title: 'Matrices and Operators', slug: { current: '02-matrices' } },
      { _id: 'la-gaussian', title: 'Gaussian Elimination', slug: { current: '03-gaussian-elimination' } },
    ],
  },
  {
    chapters: [
      { _id: 'test-pipeline', title: 'Pipeline Test: Adding Vectors', slug: { current: '00-pipeline-test' } },
    ],
  },
];

const ORIGINAL_UNLOCK_ALL = process.env.NEXT_PUBLIC_UNLOCK_ALL;

describe('isChapterLocked (T10)', () => {
  afterEach(() => {
    if (ORIGINAL_UNLOCK_ALL === undefined) {
      delete process.env.NEXT_PUBLIC_UNLOCK_ALL;
    } else {
      process.env.NEXT_PUBLIC_UNLOCK_ALL = ORIGINAL_UNLOCK_ALL;
    }
  });

  it('keeps the first chapter of every module open (modules are not locked)', () => {
    delete process.env.NEXT_PUBLIC_UNLOCK_ALL;
    expect(isChapterLocked('la-systems', MODULES, [])).toBe(false);
    expect(isChapterLocked('test-pipeline', MODULES, [])).toBe(false);
  });

  it('locks chapter 2 until chapter 1 has completedAt', () => {
    delete process.env.NEXT_PUBLIC_UNLOCK_ALL;

    expect(isChapterLocked('la-matrices', MODULES, [])).toBe(true);
    expect(
      isChapterLocked('la-matrices', MODULES, [{ chapterId: 'la-systems', completedAt: null }])
    ).toBe(true);

    expect(
      isChapterLocked('la-matrices', MODULES, [
        { chapterId: 'la-systems', completedAt: new Date() },
      ])
    ).toBe(false);

    // Chapter 3 stays locked until chapter 2 is completed
    expect(
      isChapterLocked('la-gaussian', MODULES, [
        { chapterId: 'la-systems', completedAt: new Date() },
      ])
    ).toBe(true);
  });

  it('unlocks all chapters when NEXT_PUBLIC_UNLOCK_ALL=true', () => {
    process.env.NEXT_PUBLIC_UNLOCK_ALL = 'true';
    expect(isChapterLocked('la-matrices', MODULES, [])).toBe(false);
    expect(isChapterLocked('la-gaussian', MODULES, [])).toBe(false);
  });

  it('reports the prerequisite chapter metadata for locked chapters', () => {
    expect(getPrerequisiteChapter('la-systems', MODULES)).toBeNull();
    expect(getPrerequisiteChapter('la-matrices', MODULES)).toEqual({
      id: 'la-systems',
      title: 'Systems of Linear Equations',
      slug: '01-systems-of-equations',
    });
  });
});
