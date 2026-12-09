import { evaluate } from 'mathjs';

/**
 * Quiz grading shared by the client (to show results) and the server
 * (which is the one that actually decides whether APPLY unlocks).
 * Keep this file free of server-only imports.
 */

export type QuestionType =
  | 'mcq'
  | 'true-false'
  | 'scenario'
  | 'debugging'
  | 'interpretation'
  | 'model-selection'
  | 'interview'
  | 'numerical'
  | 'ordering'
  | 'image-analysis'
  | 'multi-select'
  | 'matrix';

export type MatrixValue = Array<Array<number | string>>;

export interface QuizQuestion {
  id: string;
  type: QuestionType;
  question: string;
  options?: string[];
  items?: string[];
  rows?: number;
  cols?: number;
  correctAnswer: string | number | string[] | number[] | MatrixValue;
  rubric?: string[];
  tolerance?: number;
  explanation: string;
  code?: string;
  image?: string;
  hint?: string;
  dimension?: 'Theory' | 'Numerical' | 'Coding' | 'Practical' | 'Intuition' | 'Arch';
}

export interface PublicQuizQuestion {
  id: string;
  type: QuestionType;
  question: string;
  options?: string[];
  items?: string[];
  rows?: number;
  cols?: number;
  rubric?: string[];
  code?: string;
  image?: string;
  hint?: string;
  dimension?: 'Theory' | 'Numerical' | 'Coding' | 'Practical' | 'Intuition' | 'Arch';
}

/** What the learner submitted for one question. */
export type AnswerValue = number | string | boolean[] | number[] | MatrixValue | null;

export type QuizBreakdown = Record<string, { total: number; correct: number }>;

export const PASS_MARK = 0.8;
export const DEFAULT_NUMERICAL_TOLERANCE = 1e-9;

const SAFE_NUMERIC_PATTERN =
  /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:\s*\/\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+))?$/;

/**
 * Parses a plain number or simple fraction (e.g. "-0.67", "+3.5", "2/3") using
 * mathjs evaluate on a strictly whitelisted pattern. Returns null on malformed
 * input or division by zero without throwing.
 */
export function parseNumericValue(raw: string | number | null | undefined): number | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? raw : null;
  }
  const trimmed = raw.trim();
  if (!trimmed || !SAFE_NUMERIC_PATTERN.test(trimmed)) return null;

  try {
    const val = evaluate(trimmed);
    return typeof val === 'number' && Number.isFinite(val) ? val : null;
  } catch {
    return null;
  }
}

export function compareNumericWithTolerance(
  given: string | number | null | undefined,
  expected: string | number | null | undefined,
  tolerance: number = DEFAULT_NUMERICAL_TOLERANCE
): boolean {
  const g = parseNumericValue(given);
  const e = parseNumericValue(expected);
  if (g === null || e === null) return false;
  return Math.abs(g - e) <= tolerance;
}

export function compareMatrices(
  given: unknown,
  expected: unknown,
  tolerance: number = DEFAULT_NUMERICAL_TOLERANCE
): boolean {
  if (!Array.isArray(given) || !Array.isArray(expected) || expected.length === 0) return false;
  if (given.length !== expected.length) return false;

  for (let r = 0; r < expected.length; r += 1) {
    const gRow = given[r];
    const eRow = expected[r];
    if (!Array.isArray(gRow) || !Array.isArray(eRow) || gRow.length !== eRow.length) {
      return false;
    }
    for (let c = 0; c < eRow.length; c += 1) {
      const gCell = gRow[c];
      const eCell = eRow[c];
      if (
        (typeof gCell !== 'number' && typeof gCell !== 'string') ||
        (typeof eCell !== 'number' && typeof eCell !== 'string')
      ) {
        return false;
      }
      if (!compareNumericWithTolerance(gCell, eCell, tolerance)) {
        return false;
      }
    }
  }
  return true;
}

/** Shown (and graded) when a chapter has no quiz questions of its own. */
export const DEMO_QUESTIONS: QuizQuestion[] = [
  {
    id: 'demo-q1',
    type: 'mcq',
    question: 'Which loss function is most appropriate for a multi-class classification problem where the labels are mutually exclusive?',
    options: ['Mean Squared Error', 'Binary Cross-Entropy', 'Categorical Cross-Entropy', 'Huber Loss'],
    correctAnswer: 2,
    explanation: 'Categorical Cross-Entropy is designed for multi-class problems. Binary Cross-Entropy is for 2 classes, and MSE is typically for regression.',
  },
  {
    id: 'demo-q2',
    type: 'numerical',
    question: 'Calculate the Entropy (in bits) of a biased coin that lands heads with probability $p=0.5$.',
    hint: 'For $p=0.5$, both states have $p_i=0.5$. $\\log_2(0.5) = -1$.',
    correctAnswer: '1',
    explanation: '$H(X) = -(0.5 \\cdot (-1) + 0.5 \\cdot (-1)) = 1$. This is the maximum entropy for a binary variable.',
  },
  {
    id: 'demo-q3',
    type: 'interview',
    question: 'Briefly explain the concept of "Self-Attention" in the context of the Transformer architecture.',
    correctAnswer: [
      'Mention that it relates words within the same sequence.',
      'Explain that it uses Query, Key, and Value vectors.',
      'Mention that it allows for parallelization compared to RNNs.',
    ],
    explanation: 'Self-attention allows the model to look at other words in the input sequence to get a better encoding for the word it is currently processing.',
  },
];

export function questionsOrDemo(questions?: QuizQuestion[] | null): QuizQuestion[] {
  return questions && questions.length > 0 ? questions : DEMO_QUESTIONS;
}

export function checkCorrect(q: QuizQuestion, val: AnswerValue | undefined): boolean {
  if (val === null || val === undefined) return false;

  if (q.type === 'numerical') {
    if (typeof val !== 'string' && typeof val !== 'number') return false;
    if (typeof q.correctAnswer !== 'string' && typeof q.correctAnswer !== 'number') return false;
    return compareNumericWithTolerance(val, q.correctAnswer, q.tolerance ?? DEFAULT_NUMERICAL_TOLERANCE);
  }

  if (q.type === 'interview' || q.type === 'scenario') {
    // Self-assessed checklist: the learner ticks which rubric points they covered.
    if (!Array.isArray(val) || val.length === 0) return false;
    const rubricSize = Array.isArray(q.correctAnswer) ? q.correctAnswer.length : val.length;
    const checkedCount = val.filter(Boolean).length;
    return checkedCount >= rubricSize * 0.7;
  }

  if (q.type === 'ordering') {
    if (!Array.isArray(val) || !Array.isArray(q.correctAnswer)) return false;
    const expected = q.correctAnswer;
    if (val.length !== expected.length) return false;
    return val.every((v, idx) => v === expected[idx]);
  }

  if (q.type === 'multi-select') {
    if (!Array.isArray(val) || !Array.isArray(q.correctAnswer)) return false;
    const givenNums = Array.from(new Set(val.map((v) => Number(v)))).sort((a, b) => a - b);
    const expectedNums = Array.from(new Set(q.correctAnswer.map((v) => Number(v)))).sort(
      (a, b) => a - b
    );
    if (givenNums.length !== expectedNums.length) return false;
    if (givenNums.some((n) => !Number.isInteger(n))) return false;
    return givenNums.every((v, idx) => v === expectedNums[idx]);
  }

  if (q.type === 'matrix') {
    return compareMatrices(val, q.correctAnswer, q.tolerance ?? DEFAULT_NUMERICAL_TOLERANCE);
  }

  return val === q.correctAnswer;
}

export function dimensionLabel(q: Pick<QuizQuestion, 'dimension' | 'type'>): string {
  return q.dimension || q.type.charAt(0).toUpperCase() + q.type.slice(1).replace('-', ' ');
}

export function gradeQuiz(
  questions: QuizQuestion[],
  answers: Record<string, AnswerValue | undefined>
): { score: number; passed: boolean; breakdown: QuizBreakdown } {
  const breakdown: QuizBreakdown = {};
  let correctCount = 0;

  for (const q of questions) {
    const label = dimensionLabel(q);
    if (!breakdown[label]) breakdown[label] = { total: 0, correct: 0 };
    breakdown[label].total += 1;

    if (checkCorrect(q, answers[q.id])) {
      correctCount += 1;
      breakdown[label].correct += 1;
    }
  }

  const score = questions.length > 0 ? correctCount / questions.length : 0;
  return { score, passed: score >= PASS_MARK, breakdown };
}
