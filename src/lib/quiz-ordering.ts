import { applyPermutation, seededShufflePermutation } from '@/lib/block-grading';
import type { AnswerValue, QuizQuestion } from '@/lib/quiz-grading';

export function getQuizOrderingPermutation(
  q: { id: string; items?: string[]; options?: string[]; correctAnswer?: unknown },
  chapterId?: string
): number[] {
  const len = (q.items ?? q.options ?? []).length;
  const seed = chapterId ? `${chapterId}:${q.id}` : q.id;
  const perm = seededShufflePermutation(len, `quiz-ordering:${seed}`);

  if (
    len > 1 &&
    Array.isArray(q.correctAnswer) &&
    q.correctAnswer.length === len &&
    perm.every((v, i) => v === (q.correctAnswer as unknown[])[i])
  ) {
    [perm[0], perm[1]] = [perm[1], perm[0]];
  }

  return perm;
}

export function shufflePublicOrderingItems(
  q: QuizQuestion,
  chapterId?: string
): { items?: string[]; options?: string[] } {
  const perm = getQuizOrderingPermutation(q, chapterId);
  return {
    items: q.items ? applyPermutation(q.items, perm) : undefined,
    options: q.options ? applyPermutation(q.options, perm) : undefined,
  };
}

export function unshuffleOrderingAnswer(
  q: QuizQuestion,
  val: AnswerValue | undefined,
  chapterId?: string
): AnswerValue | undefined {
  if (q.type !== 'ordering' || !Array.isArray(val)) return val;
  const perm = getQuizOrderingPermutation(q, chapterId);
  return val.map((pubIdx) => {
    const idx = Number(pubIdx);
    return Number.isInteger(idx) && idx >= 0 && idx < perm.length ? perm[idx] : idx;
  });
}

export function mapOrderingCorrectToPublic(
  q: QuizQuestion,
  chapterId?: string
): number[] | undefined {
  if (q.type !== 'ordering' || !Array.isArray(q.correctAnswer)) return undefined;
  const perm = getQuizOrderingPermutation(q, chapterId);
  const inv = new Array<number>(perm.length);
  perm.forEach((origIdx, pubIdx) => {
    inv[origIdx] = pubIdx;
  });
  return (q.correctAnswer as number[]).map((origIdx) => inv[origIdx] ?? origIdx);
}

export function unshuffleQuizAnswers(
  questions: QuizQuestion[],
  answers: Record<string, AnswerValue | undefined>,
  chapterId?: string
): Record<string, AnswerValue | undefined> {
  const mapped: Record<string, AnswerValue | undefined> = { ...answers };
  for (const q of questions) {
    if (q.type === 'ordering' && q.id in mapped) {
      mapped[q.id] = unshuffleOrderingAnswer(q, mapped[q.id], chapterId);
    }
  }
  return mapped;
}
