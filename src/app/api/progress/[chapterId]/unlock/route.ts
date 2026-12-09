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
import { getQuizQuestionsForChapter } from '@/lib/chapter-source';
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
      const result = await submitQuiz(
        userId,
        chapterId,
        questions,
        answers as Record<string, AnswerValue | undefined>
      );
      return NextResponse.json({
        ...result.progress,
        quiz: { score: result.score, passed: result.passed, breakdown: result.breakdown },
      });
    }

    if (stage === StageType.APPLY) {
      return NextResponse.json(await markChapterComplete(userId, chapterId));
    }

    return NextResponse.json(await advanceStage(userId, chapterId, stage));
  } catch (error) {
    return errorResponse('UNLOCK_API_ERROR', error);
  }
}
