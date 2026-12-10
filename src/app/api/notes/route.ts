import { NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { errorResponse } from '@/lib/api-errors';
import { getChapterById } from '@/lib/content-loader';

export async function GET() {
  try {
    const userId = await getCurrentUserId();
    const notes = await prisma.note.findMany({
      where: { userId },
      orderBy: { updatedAt: 'desc' },
    });

    const hydrated = notes
      .filter((n) => n.content.trim().length > 0)
      .map((n) => {
        const ch = getChapterById(n.chapterId);
        return {
          id: n.id,
          chapterId: n.chapterId,
          chapterTitle: ch?.title ?? n.chapterId,
          chapterSlug: ch?.slug.current ?? null,
          content: n.content,
          updatedAt: n.updatedAt.toISOString(),
        };
      });

    return NextResponse.json({ notes: hydrated });
  } catch (error) {
    return errorResponse('NOTES_LIST_ERROR', error);
  }
}
