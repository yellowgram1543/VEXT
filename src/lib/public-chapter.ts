import type { Topic } from '@/types';
import type { PublicQuizQuestion, QuizQuestion } from '@/lib/quiz-grading';

/**
 * Strips graded answers, explanations, reference solutions, and test suites from
 * a chapter before it is serialized into client component props.
 *
 * Exception: interview and scenario quiz questions keep their checklist points
 * renamed from `correctAnswer` to `rubric`, because the learner ticks them
 * during self-assessment.
 */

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

export function toPublicQuizQuestion(q: QuizQuestion): PublicQuizQuestion {
  const pub: PublicQuizQuestion = {
    id: q.id,
    type: q.type,
    question: q.question,
  };

  if (q.options !== undefined) pub.options = [...q.options];
  if (q.items !== undefined) pub.items = [...q.items];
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

export function toPublicChapter<T extends Topic>(chapter: T): T {
  const result: Record<string, unknown> = {
    ...(chapter as unknown as Record<string, unknown>),
  };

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
        toPublicQuizQuestion(q as unknown as QuizQuestion)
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
