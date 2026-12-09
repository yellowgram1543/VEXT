import { describe, it, expect, beforeEach } from 'vitest';
import { StageType } from '@prisma/client';
import { prisma } from '../src/lib/prisma';
import {
  advanceStage,
  getTopicProgress,
  StageLockedError,
} from '../src/lib/learning-engine';

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  );
}

const CHAPTER_ID = 'test-pipeline';

describe('Practice stage completion gate (T7)', () => {
  let user: { id: string };

  beforeEach(async () => {
    await prisma.submission.deleteMany();
    await prisma.userMastery.deleteMany();
    await prisma.quizAttempt.deleteMany();
    await prisma.progress.deleteMany();
    await prisma.user.deleteMany();

    user = await prisma.user.create({ data: { email: 'practice@example.com' } });
    await getTopicProgress(user.id, CHAPTER_ID);
    await prisma.progress.update({
      where: { userId_chapterId: { userId: user.id, chapterId: CHAPTER_ID } },
      data: { highestStage: StageType.PRACTICE },
    });
  });

  async function recordPractice(questionId: string, success: boolean) {
    await prisma.submission.create({
      data: {
        userId: user.id,
        topicId: CHAPTER_ID,
        stage: StageType.PRACTICE,
        content: JSON.stringify({ questionId }),
        result: success ? 'Correct' : 'Incorrect',
        success,
      },
    });
  }

  it('refuses advancing PRACTICE until math, coding, and concept exercises are all solved', async () => {
    await expect(advanceStage(user.id, CHAPTER_ID, StageType.PRACTICE)).rejects.toThrowError(
      /t-math-1.*t-code-1.*t-concept-1/
    );

    // Failed attempts do not unlock Practice
    await recordPractice('t-math-1', false);
    await expect(advanceStage(user.id, CHAPTER_ID, StageType.PRACTICE)).rejects.toBeInstanceOf(
      StageLockedError
    );

    // Solve math + coding, leave concept unsolved
    await recordPractice('t-math-1', true);
    await recordPractice('t-code-1', true);
    await expect(advanceStage(user.id, CHAPTER_ID, StageType.PRACTICE)).rejects.toThrowError(
      /t-concept-1/
    );

    // Solve concept -> now PRACTICE advances to TEST
    await recordPractice('t-concept-1', true);
    const updated = await advanceStage(user.id, CHAPTER_ID, StageType.PRACTICE);
    expect(updated.highestStage).toBe(StageType.TEST);
  });
});
