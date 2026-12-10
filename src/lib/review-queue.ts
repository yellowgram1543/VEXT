import { prisma } from '@/lib/prisma';
import { getChapterById } from '@/lib/content-loader';
import { checkCorrect, type AnswerValue, type PublicQuizQuestion, type QuizQuestion } from '@/lib/quiz-grading';
import { checkBlockAnswer, type BlockLike, applyPermutation, seededShufflePermutation } from '@/lib/block-grading';
import { toPublicQuizQuestion } from '@/lib/public-chapter';

export const REVIEW_INTERVALS = [1, 3, 7, 16, 35] as const;

export type ReviewKind = 'quiz' | 'quick-check' | 'flip-card';

export function computeNextReviewSchedule(
  currentInterval: number,
  currentEase: number,
  correct: boolean,
  now: Date = new Date()
): { interval: number; ease: number; dueAt: Date } {
  let nextInterval: number;
  let nextEase: number;

  if (!correct) {
    nextInterval = 1;
    nextEase = Math.max(1.3, Number((currentEase - 0.2).toFixed(2)));
  } else {
    const found = REVIEW_INTERVALS.find((d) => d > currentInterval);
    nextInterval = found ?? REVIEW_INTERVALS[REVIEW_INTERVALS.length - 1];
    nextEase = Math.min(3.0, Number((currentEase + 0.1).toFixed(2)));
  }

  const dueAt = new Date(now.getTime() + nextInterval * 86_400_000);
  return { interval: nextInterval, ease: nextEase, dueAt };
}

export async function scheduleReviewItem(params: {
  userId: string;
  chapterId: string;
  itemId: string;
  kind: ReviewKind;
  dueAt?: Date;
}) {
  const { userId, chapterId, itemId, kind, dueAt = new Date() } = params;
  return prisma.reviewItem.upsert({
    where: {
      userId_chapterId_itemId_kind: { userId, chapterId, itemId, kind },
    },
    create: {
      userId,
      chapterId,
      itemId,
      kind,
      dueAt,
      interval: 0,
      ease: 2.5,
    },
    update: {
      dueAt,
      interval: 0,
    },
  });
}

function findBlockById(blocks: unknown[] | undefined, blockId: string): BlockLike | null {
  if (!Array.isArray(blocks)) return null;
  for (const raw of blocks) {
    if (!raw || typeof raw !== 'object') continue;
    const b = raw as BlockLike;
    if (b.id === blockId) return b;
    if (b.type === 'go-deeper' && b.data && typeof b.data === 'object') {
      const nested = (b.data as { blocks?: unknown[] }).blocks;
      const found = findBlockById(nested, blockId);
      if (found) return found;
    }
  }
  return null;
}

export interface HydratedReviewItem {
  id: string;
  chapterId: string;
  chapterSlug: string;
  chapterTitle: string;
  itemId: string;
  kind: ReviewKind;
  interval: number;
  dueAt: string;
  quizQuestion?: PublicQuizQuestion;
  quickCheck?: {
    id: string;
    question: string;
    format: 'numeric' | 'choice' | 'multi' | 'matrix';
    options?: string[];
    rows?: number;
    cols?: number;
  };
  flipCard?: {
    front: string;
    back: string;
  };
}

export async function getDueReviewCount(userId: string, now: Date = new Date()): Promise<number> {
  return prisma.reviewItem.count({
    where: { userId, dueAt: { lte: now } },
  });
}

export async function getDueReviewItems(
  userId: string,
  now: Date = new Date()
): Promise<HydratedReviewItem[]> {
  const rows = await prisma.reviewItem.findMany({
    where: { userId, dueAt: { lte: now } },
    orderBy: { dueAt: 'asc' },
  });

  const hydrated: HydratedReviewItem[] = [];

  for (const row of rows) {
    const chapter = getChapterById(row.chapterId);
    if (!chapter) continue;

    const base = {
      id: row.id,
      chapterId: row.chapterId,
      chapterSlug: chapter.slug.current,
      chapterTitle: chapter.title,
      itemId: row.itemId,
      kind: row.kind as ReviewKind,
      interval: row.interval,
      dueAt: row.dueAt.toISOString(),
    };

    if (row.kind === 'quiz') {
      const questions = (chapter.quiz?.questions || []) as QuizQuestion[];
      const q = questions.find((item) => item.id === row.itemId);
      if (!q) continue;
      hydrated.push({ ...base, quizQuestion: toPublicQuizQuestion(q) });
    } else if (row.kind === 'quick-check') {
      const block =
        findBlockById(chapter.understand?.blocks, row.itemId) ??
        findBlockById(chapter.reinforce?.blocks, row.itemId);
      if (!block || !block.data || typeof block.data !== 'object') continue;
      const d = block.data as Record<string, unknown>;
      hydrated.push({
        ...base,
        quickCheck: {
          id: row.itemId,
          question: String(d.question ?? ''),
          format: (d.format as 'numeric' | 'choice' | 'multi' | 'matrix') ?? 'numeric',
          options: Array.isArray(d.options) ? d.options.map(String) : undefined,
          rows: typeof d.rows === 'number' ? d.rows : undefined,
          cols: typeof d.cols === 'number' ? d.cols : undefined,
        },
      });
    } else if (row.kind === 'flip-card') {
      const [blockId, cardIdxStr] = row.itemId.split('::');
      const cardIdx = Number(cardIdxStr);
      const block =
        findBlockById(chapter.understand?.blocks, blockId) ??
        findBlockById(chapter.reinforce?.blocks, blockId);
      if (!block || !block.data || typeof block.data !== 'object') continue;
      const d = block.data as { cards?: Array<{ front: string; back: string }>; shuffle?: boolean };
      const rawCards = Array.isArray(d.cards) ? d.cards : [];
      const cards =
        d.shuffle && rawCards.length > 1
          ? applyPermutation(rawCards, seededShufflePermutation(rawCards.length, blockId))
          : rawCards;
      const card = cards[cardIdx];
      if (!card) continue;
      hydrated.push({
        ...base,
        flipCard: { front: card.front, back: card.back },
      });
    }
  }

  return hydrated;
}

export async function gradeReviewSubmission(params: {
  userId: string;
  reviewId: string;
  value?: unknown;
  selfCorrect?: boolean;
  now?: Date;
}): Promise<{
  correct: boolean;
  explanation?: string;
  nextIntervalDays: number;
  dueAt: string;
} | null> {
  const { userId, reviewId, value, selfCorrect, now = new Date() } = params;
  const item = await prisma.reviewItem.findFirst({
    where: { id: reviewId, userId },
  });
  if (!item) return null;

  const chapter = getChapterById(item.chapterId);
  if (!chapter) return null;

  let correct = false;
  let explanation: string | undefined;

  if (item.kind === 'quiz') {
    const questions = (chapter.quiz?.questions || []) as QuizQuestion[];
    const q = questions.find((x) => x.id === item.itemId);
    if (!q) return null;
    correct = checkCorrect(q, value as AnswerValue | undefined);
    explanation = q.explanation;
  } else if (item.kind === 'quick-check') {
    const block =
      findBlockById(chapter.understand?.blocks, item.itemId) ??
      findBlockById(chapter.reinforce?.blocks, item.itemId);
    if (!block) return null;
    const res = checkBlockAnswer(block, value);
    correct = res.correct;
    explanation = res.explanation;
  } else if (item.kind === 'flip-card') {
    correct = Boolean(selfCorrect);
  }

  const next = computeNextReviewSchedule(item.interval, item.ease, correct, now);
  await prisma.reviewItem.update({
    where: { id: item.id },
    data: {
      interval: next.interval,
      ease: next.ease,
      dueAt: next.dueAt,
    },
  });

  return {
    correct,
    explanation,
    nextIntervalDays: next.interval,
    dueAt: next.dueAt.toISOString(),
  };
}
