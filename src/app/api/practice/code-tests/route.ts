import { NextResponse } from 'next/server';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { errorResponse } from '@/lib/api-errors';

/**
 * POST /api/practice/code-tests
 * Body: { chapterId, questionId }
 *
 * Returns the Python assert test snippet for a practice coding exercise on demand
 * so test source is not serialized into initial page props.
 */
export async function POST(req: Request) {
  try {
    const body = (await req.json().catch(() => ({}))) as {
      chapterId?: string;
      questionId?: string;
    };

    if (!body.chapterId || !body.questionId) {
      return NextResponse.json(
        { error: 'chapterId and questionId are required' },
        { status: 400 }
      );
    }

    await getCurrentUserId();

    const chapter = getChapterById(body.chapterId);
    if (!chapter) {
      return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
    }

    const ex = chapter.practice.exercises.find(
      (e) => e.tab === 'coding' && e.id === body.questionId
    );
    if (!ex) {
      return NextResponse.json({ error: 'Coding exercise not found' }, { status: 404 });
    }

    return NextResponse.json({ tests: ex.tests || '' });
  } catch (error) {
    return errorResponse('PRACTICE_CODE_TESTS_ERROR', error);
  }
}
