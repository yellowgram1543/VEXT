import { NextResponse } from 'next/server';
import { getCurrentUserId } from '@/lib/auth';
import { errorResponse } from '@/lib/api-errors';
import {
  getDueReviewItems,
  gradeReviewSubmission,
  scheduleReviewItem,
  type ReviewKind,
} from '@/lib/review-queue';

export async function GET() {
  try {
    const userId = await getCurrentUserId();
    const items = await getDueReviewItems(userId);
    return NextResponse.json({ count: items.length, items });
  } catch (error) {
    return errorResponse('REVIEW_GET_ERROR', error);
  }
}

export async function POST(req: Request) {
  try {
    const body = (await req.json().catch(() => ({}))) as {
      action?: string;
      chapterId?: string;
      itemId?: string;
      kind?: ReviewKind;
      reviewId?: string;
      value?: unknown;
      selfCorrect?: boolean;
    };

    const userId = await getCurrentUserId();

    if (body.action === 'schedule') {
      if (!body.chapterId || !body.itemId || !body.kind) {
        return NextResponse.json(
          { error: 'chapterId, itemId, and kind are required' },
          { status: 400 }
        );
      }
      const created = await scheduleReviewItem({
        userId,
        chapterId: body.chapterId,
        itemId: body.itemId,
        kind: body.kind,
      });
      return NextResponse.json({ scheduled: true, id: created.id });
    }

    if (!body.reviewId) {
      return NextResponse.json({ error: 'reviewId is required' }, { status: 400 });
    }

    const result = await gradeReviewSubmission({
      userId,
      reviewId: body.reviewId,
      value: body.value,
      selfCorrect: body.selfCorrect,
    });

    if (!result) {
      return NextResponse.json({ error: 'Review item not found' }, { status: 404 });
    }

    return NextResponse.json(result);
  } catch (error) {
    return errorResponse('REVIEW_POST_ERROR', error);
  }
}
