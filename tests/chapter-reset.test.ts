import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { NextRequest } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '../src/lib/prisma';

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  );
}

let activeUserId = '';

vi.mock('@/lib/auth', () => ({
  getCurrentUserId: async () => activeUserId,
}));

import { GET, DELETE } from '../src/app/api/progress/[chapterId]/route';

const ORIGINAL_NODE_ENV = process.env.NODE_ENV;

describe('Progress GET attempt summary & DELETE chapter reset (T13)', () => {
  let alice: { id: string };
  let bob: { id: string };

  beforeEach(async () => {
    await prisma.submission.deleteMany();
    await prisma.quizAttempt.deleteMany();
    await prisma.progress.deleteMany();
    await prisma.userMastery.deleteMany();
    await prisma.user.deleteMany();

    alice = await prisma.user.create({ data: { email: 'alice-t13@example.com' } });
    bob = await prisma.user.create({ data: { email: 'bob-t13@example.com' } });
    activeUserId = alice.id;
  });

  afterEach(() => {
    const env = process.env as Record<string, string | undefined>;
    if (ORIGINAL_NODE_ENV === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = ORIGINAL_NODE_ENV;
  });

  it('returns quiz attempt count and bestScore from GET /api/progress/[chapterId]', async () => {
    await prisma.quizAttempt.createMany({
      data: [
        { userId: alice.id, topicId: 'test-pipeline', score: 0.6, passed: false },
        { userId: alice.id, topicId: 'test-pipeline', score: 0.8, passed: true },
      ],
    });

    const res = await GET(new NextRequest('http://localhost/api/progress/test-pipeline'), {
      params: Promise.resolve({ chapterId: 'test-pipeline' }),
    });
    const body = await res.json();
    expect(res.status).toBe(200);
    expect(body.attempts).toBe(2);
    expect(body.bestScore).toBe(0.8);
  });

  it('deletes only the user chapter rows on DELETE while preserving mastery and other users', async () => {
    await prisma.progress.createMany({
      data: [
        { userId: alice.id, chapterId: 'test-pipeline', highestStage: StageType.APPLY },
        { userId: bob.id, chapterId: 'test-pipeline', highestStage: StageType.TEST },
      ],
    });
    await prisma.submission.create({
      data: {
        userId: alice.id,
        topicId: 'test-pipeline',
        stage: StageType.PRACTICE,
        content: '{}',
        success: true,
      },
    });
    await prisma.quizAttempt.create({
      data: { userId: alice.id, topicId: 'test-pipeline', score: 0.8, passed: true },
    });
    await prisma.userMastery.create({
      data: { userId: alice.id, theoryScore: 40 },
    });

    const res = await DELETE(new NextRequest('http://localhost/api/progress/test-pipeline', { method: 'DELETE' }), {
      params: Promise.resolve({ chapterId: 'test-pipeline' }),
    });
    expect(res.status).toBe(200);

    expect(
      await prisma.progress.findUnique({
        where: { userId_chapterId: { userId: alice.id, chapterId: 'test-pipeline' } },
      })
    ).toBeNull();
    expect(await prisma.submission.count({ where: { userId: alice.id, topicId: 'test-pipeline' } })).toBe(0);
    expect(await prisma.quizAttempt.count({ where: { userId: alice.id, topicId: 'test-pipeline' } })).toBe(0);

    // UserMastery and Bob's progress remain untouched
    const mastery = await prisma.userMastery.findUnique({ where: { userId: alice.id } });
    expect(mastery?.theoryScore).toBe(40);
    const bobProgress = await prisma.progress.findUnique({
      where: { userId_chapterId: { userId: bob.id, chapterId: 'test-pipeline' } },
    });
    expect(bobProgress?.highestStage).toBe(StageType.TEST);
  });

  it('forbids DELETE on non-devOnly chapters in production', async () => {
    const env = process.env as Record<string, string | undefined>;
    env.NODE_ENV = 'production';

    const res = await DELETE(new NextRequest('http://localhost/api/progress/la-systems', { method: 'DELETE' }), {
      params: Promise.resolve({ chapterId: 'la-systems' }),
    });
    expect(res.status).toBe(403);
  });
});
