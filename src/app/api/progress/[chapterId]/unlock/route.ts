import { NextRequest, NextResponse } from 'next/server';
import { StageType } from '@prisma/client';
import {
  advanceStage,
  assertChapterUnlocked,
  markChapterComplete,
  submitQuiz,
} from '@/lib/learning-engine';
import type { AnswerValue } from '@/lib/quiz-grading';
import { getCurrentUserId } from '@/lib/auth';
import { chapterHasApply, getQuizQuestionsForChapter } from '@/lib/chapter-source';
import { unshuffleQuizAnswers } from '@/lib/quiz-ordering';
import { errorResponse } from '@/lib/api-errors';
import { STAGE_ORDER } from '@/lib/constants';

/**
 * POST /api/progress/[chapterId]/unlock
 * Body: { currentStage, answers? }
 *
 * The server decides what unlocks:
 * - UNDERSTAND / REINFORCE / PRACTICE: advance one stage, only from the highest unlocked stage.
 * - TEST: `answers` are graded here against the server's copy of the quiz.
 * - APPLY: marks the chapter complete.
 * Any `score` sent by the client is ignored.
 */
export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;
    const body = await request.json().catch(() => ({}));
    const { currentStage, answers } = body as { currentStage?: string; answers?: Record<string, unknown> };

    if (!chapterId || !currentStage || !STAGE_ORDER.includes(currentStage as StageType)) {
      return NextResponse.json({ error: 'Missing chapterId or invalid currentStage' }, { status: 400 });
    }

    const userId = await getCurrentUserId();
    await assertChapterUnlocked(userId, chapterId);
    const stage = currentStage as StageType;

    if (stage === StageType.TEST) {
      if (!answers || typeof answers !== 'object') {
        return NextResponse.json({ error: 'answers are required to submit the quiz' }, { status: 400 });
      }
      const questions = await getQuizQuestionsForChapter(chapterId);
      if (!questions) {
        return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
      }
      const hasApply = chapterHasApply(chapterId);
      const normalizedAnswers = unshuffleQuizAnswers(
        questions,
        answers as Record<string, AnswerValue | undefined>,
        chapterId
      );
      const result = await submitQuiz(
        userId,
        chapterId,
        questions,
        normalizedAnswers,
        hasApply
      );
      return NextResponse.json({
        ...result.progress,
        chapterCompleted: result.chapterCompleted,
        quiz: {
          score: result.score,
          passed: result.passed,
          breakdown: result.breakdown,
          chapterCompleted: result.chapterCompleted,
        },
      });
    }

    if (stage === StageType.APPLY) {
      if (!chapterHasApply(chapterId)) {
        return NextResponse.json({ error: 'This chapter has no Apply stage' }, { status: 400 });
      }
      return NextResponse.json(await markChapterComplete(userId, chapterId));
    }

    return NextResponse.json(await advanceStage(userId, chapterId, stage));
  } catch (error) {
    return errorResponse('UNLOCK_API_ERROR', error);
  }
}
