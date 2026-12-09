import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { markChapterComplete } from '@/lib/learning-engine';
import { getAllModules } from '@/lib/content-loader';
import { errorResponse } from '@/lib/api-errors';

function isDevOnlyChapter(chapterId: string): boolean {
  for (const mod of getAllModules()) {
    if (mod.devOnly && mod.chapters.some((c) => c._id === chapterId || c.id === chapterId)) {
      return true;
    }
  }
  return false;
}

/**
 * GET /api/progress/[chapterId]
 * Returns completion status, highest stage, and quiz attempt summary (attempts, bestScore).
 */
export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;
    const userId = await getCurrentUserId();

    const [progress, quizAttempts] = await Promise.all([
      prisma.progress.findUnique({
        where: { userId_chapterId: { userId, chapterId } },
      }),
      prisma.quizAttempt.findMany({
        where: { userId, topicId: chapterId },
        select: { score: true },
      }),
    ]);

    const attempts = quizAttempts.length;
    const bestScore =
      attempts > 0 ? Math.max(...quizAttempts.map((a) => a.score)) : null;

    return NextResponse.json({
      completed: !!progress?.completedAt,
      highestStage: progress?.highestStage ?? 'UNDERSTAND',
      attempts,
      bestScore,
    });
  } catch (error) {
    return errorResponse('PROGRESS_GET_ERROR', error);
  }
}

/**
 * POST /api/progress/[chapterId]
 * Marks the chapter complete. Refused (403) until the quiz has been passed.
 */
export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;
    const userId = await getCurrentUserId();
    await markChapterComplete(userId, chapterId);
    return NextResponse.json({ completed: true });
  } catch (error) {
    return errorResponse('PROGRESS_POST_ERROR', error);
  }
}

/**
 * DELETE /api/progress/[chapterId]
 * Deletes this user's Progress, Submission, and QuizAttempt rows for this chapter
 * (preserving UserMastery). Allowed only outside production or for devOnly chapters.
 */
export async function DELETE(
  request: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;

    if (process.env.NODE_ENV === 'production' && !isDevOnlyChapter(chapterId)) {
      return NextResponse.json(
        { error: 'Resetting chapter progress is disabled in production.' },
        { status: 403 }
      );
    }

    const userId = await getCurrentUserId();

    await prisma.$transaction([
      prisma.progress.deleteMany({ where: { userId, chapterId } }),
      prisma.submission.deleteMany({ where: { userId, topicId: chapterId } }),
      prisma.quizAttempt.deleteMany({ where: { userId, topicId: chapterId } }),
    ]);

    return NextResponse.json({ reset: true, chapterId });
  } catch (error) {
    return errorResponse('PROGRESS_DELETE_ERROR', error);
  }
}
