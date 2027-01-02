import { describe, it, expect, beforeEach, vi } from 'vitest';
import { NextRequest } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '../../src/lib/prisma';

if (!process.env.DATABASE_URL?.includes('test.db')) {
  throw new Error(
    `Refusing to run DB tests against non-test DATABASE_URL: "${process.env.DATABASE_URL ?? ''}"`
  );
}

let activeUserId = '';

vi.mock('@/lib/auth', () => ({
  getCurrentUserId: async () => activeUserId,
}));

import { POST as unlockPOST } from '../../src/app/api/progress/[chapterId]/unlock/route';
import { GET as progressGET } from '../../src/app/api/progress/[chapterId]/route';
import { getChapterById } from '../../src/lib/content-loader';
import { POST as checkAnswerPOST } from '../../src/app/api/check-answer/route';
import { GET as solutionGET } from '../../src/app/api/solution/route';
import { POST as codeTestsPOST } from '../../src/app/api/practice/code-tests/route';
import { POST as codeResultPOST } from '../../src/app/api/practice/code-result/route';
import { POST as applyTestsPOST } from '../../src/app/api/apply/tests/route';
import { POST as applyResultPOST } from '../../src/app/api/apply/result/route';

const CHAPTER = 'test-pipeline';
// The options are shuffled when a chapter is loaded, so look up where the right ones are.
const loaded = getChapterById(CHAPTER)!;
const rightPlace = (id: string) =>
  (loaded.quiz.questions as Array<{ id: string; correctAnswer: number }>).find((q) => q.id === id)!
    .correctAnswer;
const WRONG_Q1 = rightPlace('t-q1') === 0 ? 1 : 0;
const CONCEPT = loaded.practice.exercises.find((e) => e.id === 't-concept-1')!;
const RIGHT_CONCEPT = CONCEPT.correctAnswer!;
const WRONG_CONCEPT = (RIGHT_CONCEPT + 1) % CONCEPT.options!.length;
const RIGHT_QUIZ = {
  't-q1': rightPlace('t-q1'),
  't-q2': 0,
  't-q3': '5',
  't-q4': rightPlace('t-q4'),
  't-q5': [true, true, true],
};
const LONG_REFLECTION =
  'Validated mismatched vector shapes with a set comprehension and verified every NumPy summation milestone.';

function jsonNextReq(url: string, body: unknown, method = 'POST') {
  return new NextRequest(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

function jsonReq(url: string, body: unknown, method = 'POST') {
  return new Request(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

describe('Phase 1 API Route Handlers (T14)', () => {
  let alice: { id: string };
  let bob: { id: string };

  beforeEach(async () => {
    delete process.env.UNLOCK_ALL;
    await prisma.submission.deleteMany();
    await prisma.quizAttempt.deleteMany();
    await prisma.progress.deleteMany();
    await prisma.userMastery.deleteMany();
    await prisma.user.deleteMany();

    alice = await prisma.user.create({ data: { email: 'alice-api@example.com' } });
    bob = await prisma.user.create({ data: { email: 'bob-api@example.com' } });
    activeUserId = alice.id;
  });

  it('unlock enforces sequential stages, rejects skipping (403), and rejects invalid stages (400)', async () => {
    // Invalid stage -> 400
    const bad = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: 'NOT_A_STAGE',
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(bad.status).toBe(400);

    // Skipping to PRACTICE -> 403
    const skip = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.PRACTICE,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(skip.status).toBe(403);

    // Skipping to TEST with spoofed score -> 403
    const skipTest = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.TEST,
        answers: {},
        score: 1,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(skipTest.status).toBe(403);

    // In-order UNDERSTAND -> REINFORCE -> PRACTICE
    const u = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.UNDERSTAND,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(u.status).toBe(200);
    expect((await u.json()).highestStage).toBe(StageType.REINFORCE);

    const r = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.REINFORCE,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(r.status).toBe(200);
    expect((await r.json()).highestStage).toBe(StageType.PRACTICE);
  });

  it('check-answer grades quiz, practice-math, and practice-concept and records submissions', async () => {
    // Wrong math
    const badMath = await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'practice-math',
        questionId: 't-math-1',
        value: '5',
      })
    );
    expect(badMath.status).toBe(200);
    expect((await badMath.json()).correct).toBe(false);

    // Right math
    const goodMath = await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'practice-math',
        questionId: 't-math-1',
        value: '4',
      })
    );
    expect(goodMath.status).toBe(200);
    expect((await goodMath.json()).correct).toBe(true);

    // Concept wrong then right
    const badConcept = await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'practice-concept',
        questionId: 't-concept-1',
        value: WRONG_CONCEPT,
      })
    );
    expect((await badConcept.json()).correct).toBe(false);

    const goodConcept = await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'practice-concept',
        questionId: 't-concept-1',
        value: RIGHT_CONCEPT,
      })
    );
    expect((await goodConcept.json()).correct).toBe(true);

    // Quiz numerical with tolerance
    const goodQuiz = await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'quiz',
        questionId: 't-q3',
        value: '5.005',
      })
    );
    expect((await goodQuiz.json()).correct).toBe(true);
  });

  it('walks the full gated pipeline: Practice -> Quiz (fail + spoofed score ignored + pass) -> Apply -> isolation', async () => {
    // Advance to PRACTICE
    await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.UNDERSTAND,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.REINFORCE,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );

    // Practice refused before solving
    const practiceEarly = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.PRACTICE,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(practiceEarly.status).toBe(403);

    // Solution refused before coding run
    const solBefore = await solutionGET(
      new NextRequest(`http://localhost/api/solution?chapterId=${CHAPTER}&questionId=t-code-1`)
    );
    expect(solBefore.status).toBe(403);

    // Fetch coding tests, record coding pass, now solution works
    const testsRes = await codeTestsPOST(
      jsonReq('http://localhost/api/practice/code-tests', {
        chapterId: CHAPTER,
        questionId: 't-code-1',
      })
    );
    expect(testsRes.status).toBe(200);
    expect((await testsRes.json()).tests).toContain('assert');

    const codePass = await codeResultPOST(
      jsonReq('http://localhost/api/practice/code-result', {
        chapterId: CHAPTER,
        questionId: 't-code-1',
        passed: true,
        stdout: '[4 6]',
      })
    );
    expect(codePass.status).toBe(200);

    const solAfter = await solutionGET(
      new NextRequest(`http://localhost/api/solution?chapterId=${CHAPTER}&questionId=t-code-1`)
    );
    expect(solAfter.status).toBe(200);
    expect((await solAfter.json()).solution).toContain('return a + b');

    // Solve math and concept
    await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'practice-math',
        questionId: 't-math-1',
        value: '4',
      })
    );
    await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: CHAPTER,
        kind: 'practice-concept',
        questionId: 't-concept-1',
        value: RIGHT_CONCEPT,
      })
    );

    // Practice now unlocks TEST
    const practiceDone = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.PRACTICE,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(practiceDone.status).toBe(200);
    expect((await practiceDone.json()).highestStage).toBe(StageType.TEST);

    // Quiz fail (60%) WITH spoofed score: 1 -> score ignored, APPLY stays locked
    const quizFail = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.TEST,
        answers: { ...RIGHT_QUIZ, 't-q1': WRONG_Q1, 't-q5': [true, false, false] },
        score: 1,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(quizFail.status).toBe(200);
    const failBody = await quizFail.json();
    expect(failBody.highestStage).toBe(StageType.TEST);
    expect(failBody.quiz.passed).toBe(false);
    expect(failBody.quiz.score).toBeCloseTo(0.6);

    // Quiz pass (80%) -> unlocks APPLY
    const quizPass = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.TEST,
        answers: { ...RIGHT_QUIZ, 't-q1': WRONG_Q1 },
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(quizPass.status).toBe(200);
    const passBody = await quizPass.json();
    expect(passBody.highestStage).toBe(StageType.APPLY);
    expect(passBody.quiz.passed).toBe(true);
    expect(passBody.quiz.score).toBeCloseTo(0.8);

    // Apply tests endpoint works
    const applyTestsRes = await applyTestsPOST(
      jsonReq('http://localhost/api/apply/tests', { chapterId: CHAPTER })
    );
    expect(applyTestsRes.status).toBe(200);
    expect((await applyTestsRes.json()).milestones).toHaveLength(3);

    // Apply completion refused before recording milestones + reflection
    const applyEarly = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.APPLY,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(applyEarly.status).toBe(403);

    // Record Apply result -> now APPLY completes chapter
    const applyRes = await applyResultPOST(
      jsonReq('http://localhost/api/apply/result', {
        chapterId: CHAPTER,
        milestoneResults: [{ 't-m1': true }, { 't-m2': true }, { 't-m3': true }],
        reflection: LONG_REFLECTION,
      })
    );
    expect(applyRes.status).toBe(200);
    expect((await applyRes.json()).allPassed).toBe(true);

    const applyDone = await unlockPOST(
      jsonNextReq(`http://localhost/api/progress/${CHAPTER}/unlock`, {
        currentStage: StageType.APPLY,
      }),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    expect(applyDone.status).toBe(200);
    expect((await applyDone.json()).completedAt).not.toBeNull();

    // User isolation: Bob sees fresh UNDERSTAND with 0 attempts
    activeUserId = bob.id;
    const bobProg = await progressGET(
      new NextRequest(`http://localhost/api/progress/${CHAPTER}`),
      { params: Promise.resolve({ chapterId: CHAPTER }) }
    );
    const bobBody = await bobProg.json();
    expect(bobBody.completed).toBe(false);
    expect(bobBody.highestStage).toBe(StageType.UNDERSTAND);
    expect(bobBody.attempts).toBe(0);
    expect(bobBody.bestScore).toBeNull();
  });

  it('refuses locked chapter actions (403) on /unlock and /check-answer', async () => {
    // test-guide-check is chapter 2 of Test Lab: locked until test-pipeline is completed.
    const unlockLocked = await unlockPOST(
      jsonNextReq('http://localhost/api/progress/test-guide-check/unlock', {
        currentStage: StageType.UNDERSTAND,
      }),
      { params: Promise.resolve({ chapterId: 'test-guide-check' }) }
    );
    expect(unlockLocked.status).toBe(403);

    const checkLocked = await checkAnswerPOST(
      jsonReq('http://localhost/api/check-answer', {
        chapterId: 'test-guide-check',
        kind: 'quiz',
        questionId: 'q1',
        value: 0,
      })
    );
    expect(checkLocked.status).toBe(403);
  });
});
