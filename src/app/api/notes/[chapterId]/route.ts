import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { errorResponse } from '@/lib/api-errors';
import { getChapterById } from '@/lib/content-loader';

export async function GET(
  _req: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;
    const userId = await getCurrentUserId();

    const [note, submissions] = await Promise.all([
      prisma.note.findUnique({
        where: { userId_chapterId: { userId, chapterId } },
      }),
      prisma.submission.findMany({
        where: { userId, topicId: chapterId },
        orderBy: { createdAt: 'desc' },
      }),
    ]);

    const chapter = getChapterById(chapterId);
    const explainBacks: Array<{
      id: string;
      blockId: string;
      prompt: string;
      text: string;
      createdAt: string;
    }> = [];

    const seenBlocks = new Set<string>();
    for (const row of submissions) {
      try {
        const parsed = JSON.parse(row.content) as {
          kind?: string;
          blockType?: string;
          questionId?: string;
          value?: unknown;
        };
        if (parsed.kind === 'block' && parsed.blockType === 'explain-back' && parsed.questionId) {
          if (seenBlocks.has(parsed.questionId)) continue;
          seenBlocks.add(parsed.questionId);
          const valObj = parsed.value as { text?: string } | string | undefined;
          const text = typeof valObj === 'string' ? valObj : valObj?.text ?? '';
          if (!text.trim()) continue;

          const allBlocks = [
            ...(chapter?.understand?.blocks ?? []),
            ...(chapter?.reinforce?.blocks ?? []),
          ] as Array<{ id?: string; data?: { prompt?: string } }>;
          const match = allBlocks.find((b) => b.id === parsed.questionId);

          explainBacks.push({
            id: row.id,
            blockId: parsed.questionId,
            prompt: match?.data?.prompt || parsed.questionId,
            text,
            createdAt: row.createdAt.toISOString(),
          });
        }
      } catch {
        // ignore non-JSON rows
      }
    }

    return NextResponse.json({
      content: note?.content ?? '',
      updatedAt: note?.updatedAt?.toISOString() ?? null,
      explainBacks,
    });
  } catch (error) {
    return errorResponse('NOTE_GET_ERROR', error);
  }
}

export async function PUT(
  req: NextRequest,
  { params }: { params: Promise<{ chapterId: string }> }
) {
  try {
    const { chapterId } = await params;
    const body = (await req.json().catch(() => ({}))) as { content?: unknown };
    const content = typeof body.content === 'string' ? body.content : '';
    const userId = await getCurrentUserId();

    const saved = await prisma.note.upsert({
      where: { userId_chapterId: { userId, chapterId } },
      create: { userId, chapterId, content },
      update: { content },
    });

    return NextResponse.json({
      content: saved.content,
      updatedAt: saved.updatedAt.toISOString(),
    });
  } catch (error) {
    return errorResponse('NOTE_PUT_ERROR', error);
  }
}
