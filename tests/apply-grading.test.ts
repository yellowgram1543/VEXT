import { describe, it, expect, beforeEach } from 'vitest';
import fs from 'fs';
import path from 'path';
import { StageType } from '@prisma/client';
import { prisma } from '../src/lib/prisma';
import {
  getTopicProgress,
  markChapterComplete,
  StageLockedError,
} from '../src/lib/learning-engine';

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  );
}

const CHAPTER_ID = 'test-pipeline';
const LONG_REFLECTION =
  'I validated mismatched vector lengths with a set comprehension and summed arrays safely with NumPy.';

describe('Apply stage completion gate (T8)', () => {
  let user: { id: string };

  beforeEach(async () => {
    await prisma.submission.deleteMany();
    await prisma.userMastery.deleteMany();
    await prisma.quizAttempt.deleteMany();
    await prisma.progress.deleteMany();
    await prisma.user.deleteMany();

    user = await prisma.user.create({ data: { email: 'apply@example.com' } });
    await getTopicProgress(user.id, CHAPTER_ID);
    await prisma.progress.update({
      where: { userId_chapterId: { userId: user.id, chapterId: CHAPTER_ID } },
      data: { highestStage: StageType.APPLY },
    });
  });

  it('requires all milestones passed and a >= 50 char reflection before completing chapter', async () => {
    // 1. No apply result recorded yet
    await expect(markChapterComplete(user.id, CHAPTER_ID)).rejects.toBeInstanceOf(
      StageLockedError
    );

    // 2. Only 2 of 3 milestones passed
    await prisma.submission.create({
      data: {
        userId: user.id,
        topicId: CHAPTER_ID,
        stage: StageType.APPLY,
        content: JSON.stringify({
          kind: 'apply-result',
          milestoneResults: { 't-m1': true, 't-m2': true, 't-m3': false },
          reflection: LONG_REFLECTION,
        }),
        result: '2/3 milestones passed',
        success: false,
      },
    });
    await expect(markChapterComplete(user.id, CHAPTER_ID)).rejects.toThrowError(/t-m3/);

    // 3. All 3 milestones passed, but reflection too short
    await prisma.submission.create({
      data: {
        userId: user.id,
        topicId: CHAPTER_ID,
        stage: StageType.APPLY,
        content: JSON.stringify({
          kind: 'apply-result',
          milestoneResults: { 't-m1': true, 't-m2': true, 't-m3': true },
          reflection: 'Too short.',
        }),
        result: '3/3 milestones passed',
        success: false,
      },
    });
    await expect(markChapterComplete(user.id, CHAPTER_ID)).rejects.toThrowError(/50 characters/);

    // 4. All 3 milestones passed + valid reflection -> completes chapter
    await prisma.submission.create({
      data: {
        userId: user.id,
        topicId: CHAPTER_ID,
        stage: StageType.APPLY,
        content: JSON.stringify({
          kind: 'apply-result',
          milestoneResults: { 't-m1': true, 't-m2': true, 't-m3': true },
          reflection: LONG_REFLECTION,
        }),
        result: '3/3 milestones passed',
        success: true,
      },
    });
    const completed = await markChapterComplete(user.id, CHAPTER_ID);
    expect(completed.completedAt).not.toBeNull();
  });

  it('contains no Math.random or simulated setTimeout progress in ApplyCell.tsx', () => {
    const source = fs.readFileSync(
      path.join(__dirname, '../src/components/stages/ApplyCell.tsx'),
      'utf8'
    );
    expect(source).not.toContain('Math.random');
    expect(source).not.toContain('setTimeout');
  });
});
