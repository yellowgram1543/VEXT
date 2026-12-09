import { NextRequest, NextResponse } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { errorResponse } from '@/lib/api-errors';

/**
 * GET /api/solution?chapterId=...&questionId=...
 *
 * Returns the reference solution for a practice coding exercise,
 * only after the learner has at least one recorded run for that exercise.
 */
export async function GET(request: NextRequest) {
  try {
    const chapterId = request.nextUrl.searchParams.get('chapterId');
    const questionId = request.nextUrl.searchParams.get('questionId');

    if (!chapterId || !questionId) {
      return NextResponse.json(
        { error: 'chapterId and questionId query parameters are required' },
        { status: 400 }
      );
    }

    const chapter = getChapterById(chapterId);
    if (!chapter) {
      return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
    }

    const ex = chapter.practice.exercises.find(
      (e) => e.tab === 'coding' && e.id === questionId
    );
    if (!ex || !ex.solution) {
      return NextResponse.json({ error: 'Coding exercise not found' }, { status: 404 });
    }

    const userId = await getCurrentUserId();
    const submissions = await prisma.submission.findMany({
      where: {
        userId,
        topicId: chapterId,
        stage: StageType.PRACTICE,
      },
      select: { content: true },
    });

    const hasRun = submissions.some((s) => {
      try {
        const parsed = JSON.parse(s.content) as { questionId?: string };
        return parsed.questionId === questionId;
      } catch {
        return false;
      }
    });

    if (!hasRun) {
      return NextResponse.json(
        { error: 'Run the exercise at least once before viewing the solution.' },
        { status: 403 }
      );
    }

    return NextResponse.json({ solution: ex.solution });
  } catch (error) {
    return errorResponse('SOLUTION_API_ERROR', error);
  }
}
