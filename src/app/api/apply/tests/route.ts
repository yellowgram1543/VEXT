import { NextResponse } from 'next/server';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { errorResponse } from '@/lib/api-errors';

interface RawApplyMilestone {
  id: string;
  tests?: string;
}

/**
 * POST /api/apply/tests
 * Body: { chapterId }
 *
 * Returns the Apply stage test suite and per-milestone assert snippets on demand
 * so test source stays out of initial page props.
 */
export async function POST(req: Request) {
  try {
    const body = (await req.json().catch(() => ({}))) as { chapterId?: string };

    if (!body.chapterId) {
      return NextResponse.json({ error: 'chapterId is required' }, { status: 400 });
    }

    await getCurrentUserId();

    const chapter = getChapterById(body.chapterId);
    if (!chapter) {
      return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
    }
    if (!chapter.apply) {
      return NextResponse.json({ error: 'This chapter has no Apply stage' }, { status: 400 });
    }

    const milestones = (chapter.apply.milestones as RawApplyMilestone[]).map((m) => ({
      id: m.id,
      tests: typeof m.tests === 'string' ? m.tests : '',
    }));

    return NextResponse.json({
      tests: chapter.apply.tests || '',
      milestones,
    });
  } catch (error) {
    return errorResponse('APPLY_TESTS_ERROR', error);
  }
}
