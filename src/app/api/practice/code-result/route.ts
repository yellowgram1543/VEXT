import { NextResponse } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { errorResponse } from '@/lib/api-errors';

/**
 * POST /api/practice/code-result
 * Body: { chapterId, questionId, passed, stdout?, code? }
 *
 * Records a browser (Pyodide) coding exercise run as a PRACTICE Submission row.
 */
export async function POST(req: Request) {
  try {
    const body = (await req.json().catch(() => ({}))) as {
      chapterId?: string;
      questionId?: string;
      passed?: unknown;
      stdout?: unknown;
      code?: unknown;
    };

    const { chapterId, questionId, passed, stdout, code } = body;

    if (!chapterId || !questionId || typeof passed !== 'boolean') {
      return NextResponse.json(
        { error: 'chapterId, questionId, and boolean passed are required' },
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
    if (!ex) {
      return NextResponse.json({ error: 'Coding exercise not found' }, { status: 404 });
    }

    const userId = await getCurrentUserId();
    await prisma.submission.create({
      data: {
        userId,
        topicId: chapterId,
        stage: StageType.PRACTICE,
        content: JSON.stringify({
          kind: 'practice-coding',
          questionId,
          code: typeof code === 'string' ? code : '',
        }),
        result: typeof stdout === 'string' ? stdout : '',
        success: passed,
      },
    });

    return NextResponse.json({ recorded: true, passed });
  } catch (error) {
    return errorResponse('PRACTICE_CODE_RESULT_ERROR', error);
  }
}
