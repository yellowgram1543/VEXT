import { describe, it, expect, beforeEach, vi } from 'vitest';
import { NextRequest } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '../src/lib/prisma';
import { STAGE_ORDER, stagesFor } from '../src/lib/constants';
import { ChapterSchema } from '../src/content/validation';
import { getLocalChapterBySlug } from '../src/lib/content-loader';
import { toPublicChapter } from '../src/lib/public-chapter';
import { unshuffleOrderingAnswer, unshuffleQuizAnswers } from '../src/lib/quiz-ordering';
import { gradeQuiz, type QuizQuestion } from '../src/lib/quiz-grading';
import { getTopicProgress, submitQuiz } from '../src/lib/learning-engine';
import type { Topic } from '../src/types';
import fs from 'node:fs';
import path from 'node:path';

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  );
}

let activeUserId = '';

vi.mock('@/lib/auth', () => ({
  getCurrentUserId: async () => activeUserId,
}));

import { POST as unlockPOST } from '../src/app/api/progress/[chapterId]/unlock/route';
import { POST as applyTestsPOST } from '../src/app/api/apply/tests/route';
import { POST as applyResultPOST } from '../src/app/api/apply/result/route';

function jsonReq(url: string, body: unknown) {
  return new NextRequest(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

describe('Optional Apply Stage (A1-A5)', () => {
  it('stagesFor returns 4 stages without Apply and 5 stages with Apply for both shapes', () => {
    expect(stagesFor({ apply: undefined })).toEqual([
      StageType.UNDERSTAND,
      StageType.REINFORCE,
      StageType.PRACTICE,
      StageType.TEST,
    ]);
    expect(stagesFor({ stages: {} })).toHaveLength(4);
    expect(stagesFor({ apply: { instruction: 'x' } })).toEqual(STAGE_ORDER);
    expect(stagesFor({ stages: { apply: { instruction: 'x' } } })).toEqual(STAGE_ORDER);
  });

  it('validates a chapter without apply, and still rejects apply missing milestones', () => {
    const noApplyRaw = JSON.parse(
      fs.readFileSync(
        path.join(process.cwd(), 'src/content/modules/test-lab/chapters/03-no-apply.json'),
        'utf8'
      )
    );
    expect(ChapterSchema.safeParse(noApplyRaw).success).toBe(true);

    const brokenApply = {
      ...noApplyRaw,
      stages: {
        ...noApplyRaw.stages,
        apply: { instruction: 'Do it' },
      },
    };
    expect(ChapterSchema.safeParse(brokenApply).success).toBe(false);
  });

  describe('Engine & API routes for no-Apply chapter', () => {
    const NO_APPLY_ID = 'test-no-apply';
    const QUESTIONS: QuizQuestion[] = [
      {
        id: 'q1',
        type: 'mcq',
        question: '1+1?',
        options: ['1', '2'],
        correctAnswer: 1,
        explanation: '2',
      },
    ];

    beforeEach(async () => {
      await prisma.quizAttempt.deleteMany({ where: { topicId: NO_APPLY_ID } });
      await prisma.submission.deleteMany({ where: { topicId: NO_APPLY_ID } });
      await prisma.progress.deleteMany({ where: { chapterId: NO_APPLY_ID } });
      const user = await prisma.user.upsert({
        where: { id: 'no-apply-user' },
        create: { id: 'no-apply-user', name: 'NoApply' },
        update: {},
      });
      activeUserId = user.id;
      await prisma.progress.upsert({
        where: { userId_chapterId: { userId: activeUserId, chapterId: 'test-component-gallery' } },
        create: { userId: activeUserId, chapterId: 'test-component-gallery', highestStage: StageType.APPLY, completedAt: new Date() },
        update: { completedAt: new Date() },
      });
    });

    it('submitQuiz with hasApply=false sets completedAt and keeps highestStage=TEST on pass, and sets neither on fail', async () => {
      await getTopicProgress(activeUserId, NO_APPLY_ID);
      await prisma.progress.update({
        where: { userId_chapterId: { userId: activeUserId, chapterId: NO_APPLY_ID } },
        data: { highestStage: StageType.TEST },
      });

      const failRes = await submitQuiz(activeUserId, NO_APPLY_ID, QUESTIONS, { q1: 0 }, false);
      expect(failRes.passed).toBe(false);
      expect(failRes.chapterCompleted).toBe(false);
      expect(failRes.progress.completedAt).toBeNull();
      expect(failRes.progress.highestStage).toBe(StageType.TEST);

      const passRes = await submitQuiz(activeUserId, NO_APPLY_ID, QUESTIONS, { q1: 1 }, false);
      expect(passRes.passed).toBe(true);
      expect(passRes.chapterCompleted).toBe(true);
      expect(passRes.progress.completedAt).not.toBeNull();
      expect(passRes.progress.highestStage).toBe(StageType.TEST);
    });

    it('returns 400 on APPLY unlock and /api/apply/* routes for a no-Apply chapter', async () => {
      const unlockApply = await unlockPOST(
        jsonReq(`http://localhost/api/progress/${NO_APPLY_ID}/unlock`, {
          currentStage: StageType.APPLY,
        }),
        { params: Promise.resolve({ chapterId: NO_APPLY_ID }) }
      );
      expect(unlockApply.status).toBe(400);

      const testsRes = await applyTestsPOST(
        jsonReq('http://localhost/api/apply/tests', { chapterId: NO_APPLY_ID })
      );
      expect(testsRes.status).toBe(400);

      const resultRes = await applyResultPOST(
        jsonReq('http://localhost/api/apply/result', { chapterId: NO_APPLY_ID })
      );
      expect(resultRes.status).toBe(400);
    });
  });
});

describe('Quiz ordering shuffle & grading (A6)', () => {
  it('shuffles ordering items in toPublicChapter so item order differs from correctAnswer order', () => {
    const ch = getLocalChapterBySlug('01-systems-of-equations') as unknown as Topic;
    const rawOrdering = (ch.quiz?.questions ?? []).find((q) => q.type === 'ordering');
    expect(rawOrdering).toBeDefined();

    const pub = toPublicChapter(ch);
    const pubOrdering = (pub.quiz?.questions ?? []).find((q) => q.id === rawOrdering!.id);
    expect(pubOrdering).toBeDefined();

    const rawItems = (rawOrdering as unknown as { items: string[] }).items;
    const expectedTexts = (rawOrdering!.correctAnswer as unknown as number[]).map((i) => rawItems[i]);
    const pubItems = (pubOrdering as unknown as { items: string[] }).items;

    expect(pubItems).not.toEqual(expectedTexts);
  });

  it('grades 100% when learner submits the correct order in shuffled on-screen numbering', () => {
    const ch = getLocalChapterBySlug('01-systems-of-equations') as unknown as Topic;
    const rawOrdering = (ch.quiz?.questions ?? []).find((q) => q.type === 'ordering')!;
    const rawItems = (rawOrdering as unknown as { items: string[] }).items;
    const expectedTexts = (rawOrdering.correctAnswer as unknown as number[]).map((i) => rawItems[i]);

    const pub = toPublicChapter(ch);
    const pubOrdering = (pub.quiz?.questions ?? []).find((q) => q.id === rawOrdering.id)!;
    const pubItems = (pubOrdering as unknown as { items: string[] }).items;

    // Learner arranges the on-screen shuffled items into the true correct text sequence
    const onScreenSubmission = expectedTexts.map((text) => pubItems.indexOf(text));
    const normalized = unshuffleQuizAnswers(
      [rawOrdering as unknown as QuizQuestion],
      { [rawOrdering.id]: onScreenSubmission },
      ch._id
    );

    const graded = gradeQuiz([rawOrdering as unknown as QuizQuestion], normalized);
    expect(graded.score).toBe(1);

    // Also verify unshuffleOrderingAnswer directly
    expect(
      unshuffleOrderingAnswer(rawOrdering as unknown as QuizQuestion, onScreenSubmission, ch._id)
    ).toEqual(rawOrdering.correctAnswer);
  });
});
