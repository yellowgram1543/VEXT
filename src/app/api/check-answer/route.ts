import { NextResponse } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { assertChapterUnlocked } from '@/lib/learning-engine';
import { getQuizQuestionsForChapter } from '@/lib/chapter-source';
import {
  checkCorrect,
  compareMatrices,
  DEFAULT_NUMERICAL_TOLERANCE,
  type AnswerValue,
} from '@/lib/quiz-grading';
import { checkBlockAnswer, type BlockLike } from '@/lib/block-grading';
import { mapOrderingCorrectToPublic, unshuffleOrderingAnswer } from '@/lib/quiz-ordering';
import { compareExpression, compareMath, DEFAULT_EXPRESSION_TOLERANCE } from '@/lib/evaluators/math';
import { scheduleReviewItem } from '@/lib/review-queue';
import { errorResponse } from '@/lib/api-errors';

type CheckKind = 'quiz' | 'practice-math' | 'practice-concept' | 'block';

const VALID_KINDS: ReadonlySet<string> = new Set([
  'quiz',
  'practice-math',
  'practice-concept',
  'block',
]);

const WRONG_TRIES_BEFORE_REVEAL = 2;

function findBlockRecursive(blocks: unknown[] | undefined, blockId: string): BlockLike | null {
  if (!Array.isArray(blocks)) return null;
  for (const raw of blocks) {
    if (!raw || typeof raw !== 'object') continue;
    const b = raw as BlockLike;
    if (b.id === blockId) return b;
    if (b.type === 'go-deeper' && b.data && typeof b.data === 'object') {
      const nested = (b.data as { blocks?: unknown[] }).blocks;
      const found = findBlockRecursive(nested, blockId);
      if (found) return found;
    }
  }
  return null;
}

function findBlockWithStage(
  chapter: NonNullable<ReturnType<typeof getChapterById>>,
  blockId: string
): { block: BlockLike; stage: StageType } | null {
  const fromUnderstand = findBlockRecursive(chapter.understand?.blocks, blockId);
  if (fromUnderstand) return { block: fromUnderstand, stage: StageType.UNDERSTAND };

  const fromReinforce = findBlockRecursive(chapter.reinforce?.blocks, blockId);
  if (fromReinforce) return { block: fromReinforce, stage: StageType.REINFORCE };

  return null;
}

/**
 * POST /api/check-answer
 * Body: { chapterId, kind: 'quiz' | 'practice-math' | 'practice-concept' | 'block', questionId, value }
 *
 * Grades one question or interactive teaching block on the server, records a
 * Submission row, and returns feedback. Never unlocks any stage on its own.
 */
export async function POST(req: Request) {
  try {
    const body = (await req.json().catch(() => ({}))) as {
      chapterId?: string;
      kind?: string;
      questionId?: string;
      value?: unknown;
    };

    const { chapterId, kind, questionId, value } = body;

    if (!chapterId || !kind || !questionId || !VALID_KINDS.has(kind)) {
      return NextResponse.json(
        { error: 'chapterId, valid kind, and questionId are required' },
        { status: 400 }
      );
    }

    const userId = await getCurrentUserId();
    await assertChapterUnlocked(userId, chapterId);
    const typedKind = kind as CheckKind;

    if (typedKind === 'quiz') {
      const questions = await getQuizQuestionsForChapter(chapterId);
      if (!questions) {
        return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
      }
      const question = questions.find((q) => q.id === questionId);
      if (!question) {
        return NextResponse.json({ error: 'Question not found' }, { status: 404 });
      }

      const normalizedValue = unshuffleOrderingAnswer(
        question,
        value as AnswerValue | undefined,
        chapterId
      );
      const correct = checkCorrect(question, normalizedValue);
      await prisma.submission.create({
        data: {
          userId,
          topicId: chapterId,
          stage: StageType.TEST,
          content: JSON.stringify({ kind: typedKind, questionId, value }),
          result: correct ? 'Correct' : 'Incorrect',
          success: correct,
        },
      });

      if (!correct) {
        await scheduleReviewItem({
          userId,
          chapterId,
          itemId: questionId,
          kind: 'quiz',
        }).catch((e) => console.warn('Failed to schedule quiz review item:', e));
      }

      return NextResponse.json({
        correct,
        explanation: question.explanation,
        correctAnswer:
          question.type === 'ordering'
            ? mapOrderingCorrectToPublic(question, chapterId)
            : question.correctAnswer,
      });
    }

    const chapter = getChapterById(chapterId);
    if (!chapter) {
      return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
    }

    if (typedKind === 'block') {
      const located = findBlockWithStage(chapter, questionId);
      if (!located) {
        return NextResponse.json({ error: 'Block not found' }, { status: 404 });
      }

      const { block, stage } = located;
      const graded = checkBlockAnswer(block, value);

      // Count prior failed attempts by this user on this block before recording this try
      const priorFailures = await prisma.submission.findMany({
        where: {
          userId,
          topicId: chapterId,
          stage,
          success: false,
        },
        select: { content: true },
      });

      let priorWrongForBlock = 0;
      for (const row of priorFailures) {
        try {
          const parsed = JSON.parse(row.content) as { kind?: string; questionId?: string };
          if (parsed.kind === 'block' && parsed.questionId === questionId) {
            priorWrongForBlock += 1;
          }
        } catch {
          // ignore malformed historical rows
        }
      }

      await prisma.submission.create({
        data: {
          userId,
          topicId: chapterId,
          stage,
          content: JSON.stringify({
            kind: 'block',
            questionId,
            blockType: block.type,
            value,
          }),
          result: graded.correct ? 'Correct' : 'Incorrect',
          success: graded.correct,
        },
      });

      if (!graded.correct && block.type === 'quick-check') {
        await scheduleReviewItem({
          userId,
          chapterId,
          itemId: questionId,
          kind: 'quick-check',
        }).catch((e) => console.warn('Failed to schedule quick-check review item:', e));
      }

      const totalWrong = priorWrongForBlock + (graded.correct ? 0 : 1);
      const shouldReveal =
        graded.correct || Boolean(graded.alwaysReveal) || totalWrong >= WRONG_TRIES_BEFORE_REVEAL;

      const payload: {
        correct: boolean;
        explanation?: string;
        reveal?: unknown;
      } = {
        correct: graded.correct,
      };

      if (shouldReveal && graded.explanation !== undefined) {
        payload.explanation = graded.explanation;
      }
      if (shouldReveal && graded.reveal !== undefined) {
        payload.reveal = graded.reveal;
      }

      return NextResponse.json(payload);
    }

    if (typedKind === 'practice-math') {
      const ex = chapter.practice.exercises.find(
        (e) => e.tab === 'math' && e.id === questionId
      );
      if (!ex || ex.expected === undefined) {
        return NextResponse.json({ error: 'Math question not found' }, { status: 404 });
      }

      const isMatrix = ex.type === 'math-matrix' || Array.isArray(ex.expected);
      const isExpression = ex.type === 'math-expression';
      let correct: boolean;
      let storedValue: unknown;

      if (isMatrix) {
        correct = compareMatrices(
          value,
          ex.expected,
          ex.tolerance ?? DEFAULT_NUMERICAL_TOLERANCE
        );
        storedValue = value;
      } else if (isExpression) {
        const input = value === null || value === undefined ? '' : String(value);
        const exprRes = compareExpression(
          input,
          String(ex.expected),
          ex.variables,
          ex.tolerance ?? DEFAULT_EXPRESSION_TOLERANCE
        );
        if (exprRes.status === 'parse-error') {
          return NextResponse.json({
            correct: false,
            parseError: true,
            explanation: exprRes.message || "Couldn't read that expression",
          });
        }
        correct = exprRes.status === 'correct';
        storedValue = input;
      } else {
        const input = value === null || value === undefined ? '' : String(value);
        correct = compareMath(input, String(ex.expected), ex.tolerance);
        storedValue = input;
      }

      await prisma.submission.create({
        data: {
          userId,
          topicId: chapterId,
          stage: StageType.PRACTICE,
          content: JSON.stringify({ kind: typedKind, questionId, value: storedValue }),
          result: correct ? 'Correct' : 'Incorrect',
          success: correct,
        },
      });

      return NextResponse.json({
        correct,
        explanation:
          ex.hints?.[0] ||
          `Expected answer: ${Array.isArray(ex.expected) ? JSON.stringify(ex.expected) : ex.expected}`,
        correctAnswer: ex.expected,
      });
    }

    // practice-concept
    const ex = chapter.practice.exercises.find(
      (e) => e.tab === 'concept' && e.id === questionId
    );
    if (!ex || ex.correctAnswer === undefined) {
      return NextResponse.json({ error: 'Concept question not found' }, { status: 404 });
    }

    const numericVal = typeof value === 'number' ? value : Number(value);
    const correct = Number.isInteger(numericVal) && numericVal === ex.correctAnswer;

    await prisma.submission.create({
      data: {
        userId,
        topicId: chapterId,
        stage: StageType.PRACTICE,
        content: JSON.stringify({ kind: typedKind, questionId, value: numericVal }),
        result: correct ? 'Correct' : 'Incorrect',
        success: correct,
      },
    });

    return NextResponse.json({
      correct,
      explanation: ex.solution || '',
      correctAnswer: ex.correctAnswer,
    });
  } catch (error) {
    return errorResponse('CHECK_ANSWER_API_ERROR', error);
  }
}
