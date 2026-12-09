import { NextResponse } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { assertChapterUnlocked } from '@/lib/learning-engine';
import { getQuizQuestionsForChapter } from '@/lib/chapter-source';
import { checkCorrect, type AnswerValue } from '@/lib/quiz-grading';
import { compareMath } from '@/lib/evaluators/math';
import { errorResponse } from '@/lib/api-errors';

type CheckKind = 'quiz' | 'practice-math' | 'practice-concept';

const VALID_KINDS: ReadonlySet<string> = new Set(['quiz', 'practice-math', 'practice-concept']);

/**
 * POST /api/check-answer
 * Body: { chapterId, kind: 'quiz' | 'practice-math' | 'practice-concept', questionId, value }
 *
 * Grades one question on the server, records a Submission row, and returns feedback
 * ({ correct, explanation, correctAnswer }). Never unlocks any stage on its own.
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

      const correct = checkCorrect(question, value as AnswerValue | undefined);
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

      return NextResponse.json({
        correct,
        explanation: question.explanation,
        correctAnswer: question.correctAnswer,
      });
    }

    const chapter = getChapterById(chapterId);
    if (!chapter) {
      return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
    }

    if (typedKind === 'practice-math') {
      const ex = chapter.practice.exercises.find(
        (e) => e.tab === 'math' && e.id === questionId
      );
      if (!ex || ex.expected === undefined) {
        return NextResponse.json({ error: 'Math question not found' }, { status: 404 });
      }

      const input = value === null || value === undefined ? '' : String(value);
      const correct = compareMath(input, String(ex.expected), ex.tolerance);

      await prisma.submission.create({
        data: {
          userId,
          topicId: chapterId,
          stage: StageType.PRACTICE,
          content: JSON.stringify({ kind: typedKind, questionId, value: input }),
          result: correct ? 'Correct' : 'Incorrect',
          success: correct,
        },
      });

      return NextResponse.json({
        correct,
        explanation: ex.hints?.[0] || `Expected answer: ${ex.expected}`,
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
