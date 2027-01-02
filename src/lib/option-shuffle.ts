import { seededShufflePermutation } from '@/lib/block-grading';

/**
 * Shuffles the answer options of single-choice questions, so that the position of the right answer
 * gives nothing away (in the content files, it's B in three quarters of the debugging questions).
 *
 * It runs once, when the server loads a chapter, and it moves `options` and `correctAnswer` together.
 * So the page, the graders, and the review queue all see the same order, and nobody has to translate
 * an answer back. The order depends only on the chapter and the question, so it's the same on every visit.
 *
 * `ordering` questions have their own shuffle in `quiz-ordering.ts`.
 */

const SINGLE_CHOICE: ReadonlySet<unknown> = new Set([
  'mcq',
  'debugging',
  'interpretation',
  'model-selection',
  'image-analysis',
]);

/** "None of them" or "Neither" only makes sense after the other options, so it stays at the end. */
const BELONGS_AT_THE_END = /^(none|neither|all three|all of (them|these|the above))\b/i;

/** `perm[i]` is the original place of the option that's shown at place `i`. */
export function optionOrder(options: readonly unknown[], seed: string): number[] {
  const last = options.length - 1;
  const keepLast = last > 1 && BELONGS_AT_THE_END.test(String(options[last]).trim());
  const order = seededShufflePermutation(keepLast ? last : options.length, `options:${seed}`);
  return keepLast ? [...order, last] : order;
}

function shuffled<T extends Record<string, unknown>>(question: T, seed: string): T {
  const { options, correctAnswer } = question;
  if (!Array.isArray(options) || options.length < 2) return question;
  const hasIndex = Number.isInteger(correctAnswer);
  if (hasIndex && ((correctAnswer as number) < 0 || (correctAnswer as number) >= options.length)) {
    return question;
  }
  const order = optionOrder(options, seed);
  return {
    ...question,
    options: order.map((i) => options[i]),
    ...(hasIndex ? { correctAnswer: order.indexOf(correctAnswer as number) } : {}),
  };
}

/** A quiz question. True/false questions and all the types without single-choice options stay as they are. */
export function shuffleQuizQuestion<T>(question: T, chapterId: string): T {
  const q = question as Record<string, unknown> | null;
  if (!q || typeof q !== 'object' || !SINGLE_CHOICE.has(q.type) || !Number.isInteger(q.correctAnswer)) {
    return question;
  }
  return shuffled(q, `${chapterId}:${String(q.id)}`) as T;
}

/** A question of the concept tab in Practice. They have no type of their own. */
export function shuffleConceptQuestion<T extends object>(question: T, chapterId: string): T {
  const q = question as Record<string, unknown>;
  if (!Number.isInteger(q.correctAnswer)) return question;
  return shuffled(q, `${chapterId}:${String(q.id)}`) as T;
}

/** Prediction prompts (also inside a go-deeper block) store their answer as text, so only the options move. */
export function shuffleBlockOptions(block: unknown, chapterId: string): unknown {
  if (!block || typeof block !== 'object') return block;
  const b = block as Record<string, unknown>;
  const data = b.data as Record<string, unknown> | undefined;
  if (!data || typeof data !== 'object' || Array.isArray(data)) return block;
  if (b.type === 'prediction-prompt') {
    return { ...b, data: shuffled(data, `${chapterId}:${String(b.id)}`) };
  }
  if (b.type === 'go-deeper' && Array.isArray(data.blocks)) {
    return { ...b, data: { ...data, blocks: data.blocks.map((n) => shuffleBlockOptions(n, chapterId)) } };
  }
  return block;
}
