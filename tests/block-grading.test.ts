import { describe, it, expect, beforeEach, vi } from 'vitest';
import { StageType } from '@prisma/client';
import {
  checkBlockAnswer,
  seededShufflePermutation,
  applyPermutation,
  type BlockLike,
} from '@/lib/block-grading';
import { sanitizeBlock } from '@/lib/public-chapter';
import { prisma } from '@/lib/prisma';

const TEST_USER = 'test-block-grading-user';

vi.mock('@/lib/auth', () => ({
  GUEST_USER_ID: TEST_USER,
  getCurrentUserId: async () => TEST_USER,
  authOptions: {},
}));

describe('block-grading unit tests (C0.7)', () => {
  it('grades quick-check numeric, choice, multi, and matrix formats', () => {
    const numBlock: BlockLike = {
      id: 'qc-num',
      type: 'quick-check',
      data: { format: 'numeric', answer: '7', tolerance: 0.01, explanation: 'Sum is 7' },
    };
    expect(checkBlockAnswer(numBlock, '7').correct).toBe(true);
    expect(checkBlockAnswer(numBlock, '7.005').correct).toBe(true);
    expect(checkBlockAnswer(numBlock, '8').correct).toBe(false);

    const choiceBlock: BlockLike = {
      id: 'qc-choice',
      type: 'quick-check',
      data: { format: 'choice', options: ['A', 'B', 'C'], answer: 1 },
    };
    expect(checkBlockAnswer(choiceBlock, 1).correct).toBe(true);
    expect(checkBlockAnswer(choiceBlock, 0).correct).toBe(false);

    const multiBlock: BlockLike = {
      id: 'qc-multi',
      type: 'quick-check',
      data: { format: 'multi', options: ['A', 'B', 'C'], answer: [0, 2] },
    };
    expect(checkBlockAnswer(multiBlock, [2, 0]).correct).toBe(true);
    expect(checkBlockAnswer(multiBlock, [0]).correct).toBe(false);

    const matrixBlock: BlockLike = {
      id: 'qc-mat',
      type: 'quick-check',
      data: {
        format: 'matrix',
        answer: [
          [1, 0],
          [0, 1],
        ],
        tolerance: 0.01,
      },
    };
    expect(
      checkBlockAnswer(matrixBlock, [
        ['1', '0'],
        ['0', '1.005'],
      ]).correct
    ).toBe(true);
    expect(
      checkBlockAnswer(matrixBlock, [
        [1, 1],
        [0, 1],
      ]).correct
    ).toBe(false);
  });

  it('grades fill-step blanks in numeric and expression formats', () => {
    const block: BlockLike = {
      id: 'fs-l2',
      type: 'fill-step',
      data: {
        steps: [
          { content: '$\\|(2, -3, 6)\\|_2$' },
          { blank: true, prompt: '$= \\sqrt{?}$', format: 'numeric', answer: '49' },
          { blank: true, prompt: 'Derivative of $x^2$', format: 'expression', answer: '2*x' },
        ],
        explanation: '$4 + 9 + 36 = 49$.',
      },
    };
    expect(checkBlockAnswer(block, { 1: '49' }).correct).toBe(true);
    expect(checkBlockAnswer(block, { 1: '48' }).correct).toBe(false);
    expect(checkBlockAnswer(block, { stepIndex: 2, answer: 'x + x' }).correct).toBe(true);
  });

  it('grades spot-the-error line index', () => {
    const block: BlockLike = {
      id: 'ste-1',
      type: 'spot-the-error',
      data: { lines: ['a', 'b', 'c', 'bad'], errorLine: 3, explanation: 'Line 4 is wrong' },
    };
    expect(checkBlockAnswer(block, 3).correct).toBe(true);
    expect(checkBlockAnswer(block, 1).correct).toBe(false);
  });

  it('grades drag-order consistently with deterministically shuffled public items', () => {
    const raw: BlockLike = {
      id: 'do-gram-schmidt',
      type: 'drag-order',
      data: {
        items: ['Step A', 'Step B', 'Step C', 'Step D'],
        correctOrder: [0, 1, 2, 3],
        explanation: 'Order matters.',
      },
    };

    const pub = sanitizeBlock(raw) as { data: { items: string[]; correctOrder?: unknown } };
    expect(pub.data.correctOrder).toBeUndefined();
    expect(pub.data.items).not.toEqual(['Step A', 'Step B', 'Step C', 'Step D']);

    // Learner orders the shuffled public items back into A, B, C, D
    const learnerIndices = ['Step A', 'Step B', 'Step C', 'Step D'].map((label) =>
      pub.data.items.indexOf(label)
    );
    const res = checkBlockAnswer(raw, learnerIndices);
    expect(res.correct).toBe(true);
    expect(res.reveal).toEqual(learnerIndices);

    const wrong = [...learnerIndices].reverse();
    expect(checkBlockAnswer(raw, wrong).correct).toBe(false);
  });

  it('grades matching pairs consistently with deterministically shuffled right column', () => {
    const raw: BlockLike = {
      id: 'm-losses',
      type: 'matching',
      data: {
        left: ['MSE', 'MAE', 'Cross-entropy'],
        right: ['Classification', 'Robust regression', 'Punishes big errors'],
        correctPairs: [
          [0, 2],
          [1, 1],
          [2, 0],
        ],
      },
    };

    const pub = sanitizeBlock(raw) as {
      data: { left: string[]; right: string[]; correctPairs?: unknown };
    };
    expect(pub.data.correctPairs).toBeUndefined();

    const perm = seededShufflePermutation(3, 'm-losses');
    expect(pub.data.right).toEqual(
      applyPermutation(['Classification', 'Robust regression', 'Punishes big errors'], perm)
    );

    const learnerPairs: [number, number][] = [
      [0, pub.data.right.indexOf('Punishes big errors')],
      [1, pub.data.right.indexOf('Robust regression')],
      [2, pub.data.right.indexOf('Classification')],
    ];
    expect(checkBlockAnswer(raw, learnerPairs).correct).toBe(true);
    expect(
      checkBlockAnswer(raw, [
        [0, 0],
        [1, 1],
        [2, 2],
      ]).correct
    ).toBe(false);
  });

  it('grades code-trace predictions, explain-back, prediction-prompt, and tensor-shape quiz', () => {
    const traceBlock: BlockLike = {
      id: 'ct-1',
      type: 'code-trace',
      data: {
        trace: [{ line: 1, vars: { x: 4 } }, { line: 2, vars: { x: 2 }, note: 'Halved' }],
        predict: [{ atStep: 1, variable: 'x', answer: '2' }],
      },
    };
    expect(checkBlockAnswer(traceBlock, { atStep: 1, variable: 'x', answer: '2.0' }).correct).toBe(
      true
    );
    expect(checkBlockAnswer(traceBlock, { atStep: 1, variable: 'x', answer: '3' }).correct).toBe(
      false
    );

    const explainBlock: BlockLike = {
      id: 'eb-1',
      type: 'explain-back',
      data: {
        minChars: 10,
        modelAnswer: 'Corners on axes yield zero weights.',
        rubric: ['Diamond ball', 'Corner optimum', 'Zero coordinate'],
      },
    };
    expect(checkBlockAnswer(explainBlock, { text: 'too short' }).correct).toBe(false);
    const validExplain = checkBlockAnswer(explainBlock, {
      text: 'The L1 ball is a diamond with corners on axes.',
      checked: [true, true, false],
    });
    expect(validExplain.correct).toBe(false); // 2/3 < 0.7
    expect(validExplain.reveal).toBe('Corners on axes yield zero weights.');
    const passedExplain = checkBlockAnswer(explainBlock, {
      text: 'The L1 ball is a diamond with corners on axes.',
      checked: [true, true, true],
    });
    expect(passedExplain.correct).toBe(true);

    const predBlock: BlockLike = {
      id: 'pred-1',
      type: 'prediction-prompt',
      data: { answer: '5', explanation: '3-4-5 triangle' },
    };
    expect(checkBlockAnswer(predBlock, 'I think 5').correct).toBe(true);

    const tensorBlock: BlockLike = {
      id: 'ts-1',
      type: 'visualizer',
      data: {
        lens: 'tensor-shape',
        visualizerData: {
          steps: [{ label: 'Pool', shape: [32, 16, 14, 14] }],
          quiz: [{ atStep: 0, answer: [32, 16, 14, 14] }],
        },
      },
    };
    expect(checkBlockAnswer(tensorBlock, { atStep: 0, shape: '32, 16, 14, 14' }).correct).toBe(
      true
    );
    expect(checkBlockAnswer(tensorBlock, { atStep: 0, shape: [32, 16, 7, 7] }).correct).toBe(
      false
    );
  });
});

describe('POST /api/check-answer kind="block" (C0.7)', () => {
  beforeEach(async () => {
    expect(process.env.DATABASE_URL).toContain('test.db');
    await prisma.submission.deleteMany({ where: { userId: TEST_USER } });
    await prisma.progress.deleteMany({ where: { userId: TEST_USER } });
    await prisma.user.upsert({
      where: { id: TEST_USER },
      create: { id: TEST_USER, name: 'Block Test User' },
      update: {},
    });
  });

  it('records UNDERSTAND Submission for a prediction-prompt block without unlocking any stage', async () => {
    const { POST } = await import('@/app/api/check-answer/route');
    const req = new Request('http://localhost:3000/api/check-answer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        chapterId: 'ag-norms',
        kind: 'block',
        questionId: 'prediction-ones',
        value: 'The L2 norm will be smaller or equal',
      }),
    });

    const res = await POST(req);
    expect(res.status).toBe(200);
    const data = (await res.json()) as { correct: boolean; reveal?: unknown };
    expect(data.correct).toBe(true);
    expect(data.reveal).toBeTruthy();

    const subs = await prisma.submission.findMany({
      where: { userId: TEST_USER, topicId: 'ag-norms' },
    });
    expect(subs).toHaveLength(1);
    expect(subs[0].stage).toBe(StageType.UNDERSTAND);

    // Must never unlock a stage on its own
    const prog = await prisma.progress.findUnique({
      where: { userId_chapterId: { userId: TEST_USER, chapterId: 'ag-norms' } },
    });
    expect(prog).toBeNull();
  });

  it('withholds reveal on 1st wrong try and returns reveal on 2nd wrong try', async () => {
    const { POST } = await import('@/app/api/check-answer/route');

    // Submit empty prediction twice (fails prediction-prompt check) to exercise the 2-wrong-tries threshold
    const makeReq = () =>
      new Request('http://localhost:3000/api/check-answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chapterId: 'ag-norms',
          kind: 'block',
          questionId: 'prediction-ones',
          value: '',
        }),
      });

    const firstRes = await POST(makeReq());
    expect(firstRes.status).toBe(200);
    const firstJson = (await firstRes.json()) as {
      correct: boolean;
      reveal?: unknown;
      explanation?: string;
    };
    expect(firstJson.correct).toBe(false);
    expect(firstJson.reveal).toBeUndefined();

    const secondRes = await POST(makeReq());
    expect(secondRes.status).toBe(200);
    const secondJson = (await secondRes.json()) as {
      correct: boolean;
      reveal?: unknown;
      explanation?: string;
    };
    expect(secondJson.correct).toBe(false);
    expect(secondJson.reveal).toBeTruthy();
  });
});
