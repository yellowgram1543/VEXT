import type { Topic } from '@/types';
import type { PublicQuizQuestion, QuizQuestion } from '@/lib/quiz-grading';
import { applyPermutation, seededShufflePermutation } from '@/lib/block-grading';
import { shufflePublicOrderingItems } from '@/lib/quiz-ordering';

/**
 * Strips graded answers, explanations, reference solutions, and test suites from
 * a chapter before it is serialized into client component props.
 *
 * Exceptions (per docs/PHASE_1_NOTES.md & docs/COMPONENTS.md Rule 0.4):
 * - Interview and scenario quiz questions keep their checklist points renamed
 *   from `correctAnswer` to `rubric`.
 * - `prediction-prompt` blocks are non-graded and keep their `answer` / `explanation`.
 * - `runnable-code` keeps `expectedOutput` (demo output, not a secret field).
 */

export const SECRET_BLOCK_FIELDS: ReadonlySet<string> = new Set([
  'answer',
  'answers',
  'correctAnswer',
  'correctOrder',
  'correctPairs',
  'solution',
  'expected',
  'tests',
  'errorLine',
  'modelAnswer',
]);

interface RawExerciseLike {
  id: string;
  tab?: 'math' | 'coding' | 'concept' | string;
  answer?: unknown;
  expected?: unknown;
  solution?: unknown;
  tests?: unknown;
  correctAnswer?: unknown;
  explanation?: unknown;
  [key: string]: unknown;
}

interface RawMilestoneLike {
  id: string;
  title: string;
  description: string;
  tests?: unknown;
  [key: string]: unknown;
}

export function toPublicQuizQuestion(q: QuizQuestion, chapterId?: string): PublicQuizQuestion {
  const pub: PublicQuizQuestion = {
    id: q.id,
    type: q.type,
    question: q.question,
  };

  if (q.type === 'ordering') {
    const shuffled = shufflePublicOrderingItems(q, chapterId);
    if (shuffled.options !== undefined) pub.options = shuffled.options;
    if (shuffled.items !== undefined) pub.items = shuffled.items;
  } else {
    if (q.options !== undefined) pub.options = [...q.options];
    if (q.items !== undefined) pub.items = [...q.items];
  }
  if (q.rows !== undefined) pub.rows = q.rows;
  if (q.cols !== undefined) pub.cols = q.cols;
  if (q.code !== undefined) pub.code = q.code;
  if (q.image !== undefined) pub.image = q.image;
  if (q.hint !== undefined) pub.hint = q.hint;
  if (q.dimension !== undefined) pub.dimension = q.dimension;

  if (q.type === 'interview' || q.type === 'scenario') {
    const points = Array.isArray(q.rubric)
      ? q.rubric
      : Array.isArray(q.correctAnswer)
        ? q.correctAnswer.map(String)
        : [];
    pub.rubric = [...points];
  }

  return pub;
}

function sanitizeExercise(ex: RawExerciseLike): Record<string, unknown> {
  const copy: Record<string, unknown> = { ...ex };
  delete copy.answer;
  delete copy.expected;
  delete copy.solution;
  delete copy.tests;
  delete copy.correctAnswer;
  delete copy.explanation;
  return copy;
}

function sanitizeMilestone(m: RawMilestoneLike): Record<string, unknown> {
  const copy: Record<string, unknown> = { ...m };
  delete copy.tests;
  return copy;
}

/** Recursively removes every secret key from an arbitrary JSON value. */
function stripSecretKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => stripSecretKeysDeep(item));
  }
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, val] of Object.entries(value as Record<string, unknown>)) {
      if (SECRET_BLOCK_FIELDS.has(key)) continue;
      out[key] = stripSecretKeysDeep(val);
    }
    return out;
  }
  return value;
}

/**
 * Sanitizes a single teaching block (including nested `go-deeper` blocks and
 * `visualizerData`). Shuffles `drag-order` items and `matching` right items
 * deterministically using the block's `id` as the seed.
 */
export function sanitizeBlock(rawBlock: unknown): unknown {
  if (!rawBlock || typeof rawBlock !== 'object' || Array.isArray(rawBlock)) {
    return rawBlock;
  }

  const block = rawBlock as Record<string, unknown>;
  const type = typeof block.type === 'string' ? block.type : '';
  const id = typeof block.id === 'string' ? block.id : '';

  // Exception per PHASE_1_NOTES: prediction-prompt is not graded and stays public.
  if (type === 'prediction-prompt') {
    return { ...block };
  }

  const copy: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(block)) {
    if (SECRET_BLOCK_FIELDS.has(key)) continue;
    copy[key] = val;
  }

  if (copy.data && typeof copy.data === 'object' && !Array.isArray(copy.data)) {
    const rawData = copy.data as Record<string, unknown>;
    const sanitizedData = stripSecretKeysDeep(rawData) as Record<string, unknown>;

    // Recursively sanitize nested blocks inside go-deeper
    if (type === 'go-deeper' && Array.isArray(rawData.blocks)) {
      sanitizedData.blocks = rawData.blocks.map((nested) => sanitizeBlock(nested));
    }

    // Deterministically shuffle drag-order items
    if (type === 'drag-order' && Array.isArray(sanitizedData.items)) {
      const perm = seededShufflePermutation(sanitizedData.items.length, id || 'drag-order');
      sanitizedData.items = applyPermutation(sanitizedData.items, perm);
    }

    // Deterministically shuffle matching right column
    if (type === 'matching' && Array.isArray(sanitizedData.right)) {
      const perm = seededShufflePermutation(sanitizedData.right.length, id || 'matching');
      sanitizedData.right = applyPermutation(sanitizedData.right, perm);
    }

    copy.data = sanitizedData;
  } else if (Array.isArray(copy.data)) {
    copy.data = stripSecretKeysDeep(copy.data);
  }

  return copy;
}

export function toPublicChapter<T extends Topic>(chapter: T): T {
  const result: Record<string, unknown> = {
    ...(chapter as unknown as Record<string, unknown>),
  };

  if (chapter.understand) {
    const understandCopy: Record<string, unknown> = { ...chapter.understand };
    if (Array.isArray(chapter.understand.blocks)) {
      understandCopy.blocks = chapter.understand.blocks.map((b) => sanitizeBlock(b));
    }
    result.understand = understandCopy;
  }

  if (chapter.reinforce) {
    const reinforceCopy: Record<string, unknown> = { ...chapter.reinforce };
    if (Array.isArray(chapter.reinforce.blocks)) {
      reinforceCopy.blocks = chapter.reinforce.blocks.map((b) => sanitizeBlock(b));
    }
    result.reinforce = reinforceCopy;
  }

  if (chapter.practice?.exercises) {
    result.practice = {
      ...chapter.practice,
      exercises: chapter.practice.exercises.map((ex) =>
        sanitizeExercise(ex as RawExerciseLike)
      ),
    };
  }

  if (chapter.quiz?.questions) {
    result.quiz = {
      ...chapter.quiz,
      questions: chapter.quiz.questions.map((q) =>
        toPublicQuizQuestion(q as unknown as QuizQuestion, chapter._id)
      ),
    };
  }

  if (chapter.apply) {
    const applyCopy: Record<string, unknown> = { ...chapter.apply };
    delete applyCopy.tests;
    if (Array.isArray(chapter.apply.milestones)) {
      applyCopy.milestones = chapter.apply.milestones.map((m) =>
        sanitizeMilestone(m as RawMilestoneLike)
      );
    }
    result.apply = applyCopy;
  }

  return result as T;
}
