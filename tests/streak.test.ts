import { describe, it, expect, beforeEach } from 'vitest';
import { StageType } from '@prisma/client';
import { prisma } from '../src/lib/prisma';
import { computeStreakFromDates, getUserStreak } from '../src/lib/streak';

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  );
}

describe('Daily learning streak (T11)', () => {
  let user: { id: string };

  beforeEach(async () => {
    await prisma.submission.deleteMany();
    await prisma.quizAttempt.deleteMany();
    await prisma.progress.deleteMany();
    await prisma.userMastery.deleteMany();
    await prisma.user.deleteMany();

    user = await prisma.user.create({ data: { email: 'streak@example.com' } });
  });

  it('computes consecutive days in Asia/Kolkata accurately', () => {
    const now = new Date('2026-12-09T12:00:00+05:30');
    expect(computeStreakFromDates([], now)).toBe(0);

    // Single activity today
    expect(computeStreakFromDates([new Date('2026-12-09T09:00:00+05:30')], now)).toBe(1);

    // Multiple activities on consecutive days ending today
    expect(
      computeStreakFromDates(
        [
          new Date('2026-12-09T09:00:00+05:30'),
          new Date('2026-12-09T10:00:00+05:30'),
          new Date('2026-12-08T22:00:00+05:30'),
          new Date('2026-12-07T08:00:00+05:30'),
          new Date('2026-12-05T08:00:00+05:30'), // gap on Dec 6
        ],
        now
      )
    ).toBe(3);

    // Streak ending yesterday is still active
    expect(
      computeStreakFromDates(
        [
          new Date('2026-12-08T20:00:00+05:30'),
          new Date('2026-12-07T20:00:00+05:30'),
        ],
        now
      )
    ).toBe(2);

    // Activity 2 days ago resets streak to 0
    expect(computeStreakFromDates([new Date('2026-12-07T20:00:00+05:30')], now)).toBe(0);
  });

  it('returns 0 for a fresh user and 1 after one submission today', async () => {
    expect(await getUserStreak(user.id)).toBe(0);

    await prisma.submission.create({
      data: {
        userId: user.id,
        topicId: 'test-pipeline',
        stage: StageType.PRACTICE,
        content: '{}',
        result: 'Correct',
        success: true,
      },
    });

    expect(await getUserStreak(user.id)).toBe(1);
  });
});
