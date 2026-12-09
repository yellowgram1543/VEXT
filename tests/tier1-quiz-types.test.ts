import { describe, it, expect } from 'vitest';
import { checkCorrect, compareMatrices, type QuizQuestion } from '@/lib/quiz-grading';
import { QuizQuestionSchema, PracticeMathQuestionSchema } from '@/content/validation';
import { toPublicQuizQuestion } from '@/lib/public-chapter';

describe('Tier 1 quiz and answer types (Q1-Q3)', () => {
  it('Q2: grades multi-select with exact set equality regardless of order', () => {
    const q: QuizQuestion = {
      id: 'q-ms',
      type: 'multi-select',
      question: 'Which are norms?',
      options: ['L1', 'Squared L2', 'L-inf', 'Semi-norm'],
      correctAnswer: [0, 2],
      explanation: 'L1 and L-inf satisfy all 3 norm axioms.',
    };

    expect(QuizQuestionSchema.safeParse(q).success).toBe(true);
    expect(checkCorrect(q, [0, 2])).toBe(true);
    expect(checkCorrect(q, [2, 0])).toBe(true);
    expect(checkCorrect(q, [0])).toBe(false);
    expect(checkCorrect(q, [0, 1, 2])).toBe(false);
    expect(checkCorrect(q, [])).toBe(false);

    const pub = toPublicQuizQuestion(q);
    expect(pub.options).toEqual(q.options);
    expect('correctAnswer' in pub).toBe(false);
  });

  it('Q3: grades matrix quiz and practice-math questions with fractions and tolerance', () => {
    const q: QuizQuestion = {
      id: 'q-mat',
      type: 'matrix',
      question: 'Enter the 2x2 matrix.',
      rows: 2,
      cols: 2,
      correctAnswer: [
        [0.5, 2],
        [3, 4],
      ],
      tolerance: 0.001,
      explanation: 'Check each entry.',
    };

    expect(QuizQuestionSchema.safeParse(q).success).toBe(true);
    expect(
      checkCorrect(q, [
        ['1/2', '2'],
        ['3.0005', '4'],
      ])
    ).toBe(true);
    expect(
      checkCorrect(q, [
        ['1/2', '2'],
        ['3.1', '4'],
      ])
    ).toBe(false);
    expect(compareMatrices([[1, 2]], [[1, 2], [3, 4]])).toBe(false);

    const pub = toPublicQuizQuestion(q);
    expect(pub.rows).toBe(2);
    expect(pub.cols).toBe(2);
    expect('correctAnswer' in pub).toBe(false);

    const validPractice = PracticeMathQuestionSchema.safeParse({
      id: 'pm-mat',
      type: 'math-matrix',
      question: 'Compute $2 I_2$.',
      rows: 2,
      cols: 2,
      answer: [
        [2, 0],
        [0, 2],
      ],
      tolerance: 0.001,
    });
    expect(validPractice.success).toBe(true);

    const badShapePractice = PracticeMathQuestionSchema.safeParse({
      id: 'pm-mat-bad',
      type: 'math-matrix',
      question: 'Bad shape',
      rows: 2,
      cols: 2,
      answer: [[1, 2, 3]],
    });
    expect(badShapePractice.success).toBe(false);
  });
});
