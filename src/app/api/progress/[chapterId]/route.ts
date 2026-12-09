import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { markChapterComplete } from '@/lib/learning-engine';
import { errorResponse } from '@/lib/api-errors';

/**
 * GET /api/progress/[chapterId]
 * Returns whether the current user has completed the chapter.
 */
export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;
    const userId = await getCurrentUserId();

    const progress = await prisma.progress.findUnique({
      where: { userId_chapterId: { userId, chapterId } },
    });

    return NextResponse.json({
      completed: !!progress?.completedAt,
      highestStage: progress?.highestStage ?? 'UNDERSTAND',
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
