import { NextResponse } from 'next/server';
import { StageType } from '@prisma/client';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import { errorResponse } from '@/lib/api-errors';

export const MIN_REFLECTION_LENGTH = 50;

function normalizeMilestoneResults(input: unknown): Record<string, boolean> {
  const map: Record<string, boolean> = {};
  if (!input) return map;

  if (Array.isArray(input)) {
    for (const item of input) {
      if (!item || typeof item !== 'object') continue;
      const obj = item as Record<string, unknown>;
      if (typeof obj.id === 'string' && typeof obj.passed === 'boolean') {
        map[obj.id] = obj.passed;
      } else {
        for (const [k, v] of Object.entries(obj)) {
          if (typeof v === 'boolean') map[k] = v;
        }
      }
    }
    return map;
  }

  if (typeof input === 'object') {
    for (const [k, v] of Object.entries(input as Record<string, unknown>)) {
      if (typeof v === 'boolean') map[k] = v;
    }
  }

  return map;
}

/**
 * POST /api/apply/result
 * Supports:
 * 1. Saving design strategy: { chapterId, kind: 'design', designDoc }
 * 2. Recording gauntlet & postmortem: { chapterId, milestoneResults, reflection, code? }
 */
export async function POST(req: Request) {
  try {
    const body = (await req.json().catch(() => ({}))) as {
      chapterId?: string;
      kind?: string;
      designDoc?: unknown;
      milestoneResults?: unknown;
      reflection?: unknown;
      code?: unknown;
    };

    const { chapterId } = body;
    if (!chapterId) {
      return NextResponse.json({ error: 'chapterId is required' }, { status: 400 });
    }

    const chapter = getChapterById(chapterId);
    if (!chapter) {
      return NextResponse.json({ error: 'Chapter not found' }, { status: 404 });
    }
    if (!chapter.apply) {
      return NextResponse.json({ error: 'This chapter has no Apply stage' }, { status: 400 });
    }

    const userId = await getCurrentUserId();

    if (body.kind === 'design') {
      await prisma.submission.create({
        data: {
          userId,
          topicId: chapterId,
          stage: StageType.APPLY,
          content: JSON.stringify({
            kind: 'apply-design',
            designDoc: body.designDoc ?? {},
          }),
          result: 'Design saved',
          success: true,
        },
      });
      return NextResponse.json({ saved: true });
    }

    const milestoneMap = normalizeMilestoneResults(body.milestoneResults);
    const reflection = typeof body.reflection === 'string' ? body.reflection.trim() : '';
    const requiredIds = (chapter.apply.milestones as Array<{ id: string }>).map((m) => m.id);
    const passedCount = requiredIds.filter((id) => milestoneMap[id] === true).length;
    const totalCount = requiredIds.length;
    const allPassed = totalCount > 0 && passedCount === totalCount;
    const hasReflection = reflection.length >= MIN_REFLECTION_LENGTH;

    await prisma.submission.create({
      data: {
        userId,
        topicId: chapterId,
        stage: StageType.APPLY,
        content: JSON.stringify({
          kind: 'apply-result',
          milestoneResults: milestoneMap,
          reflection,
          code: typeof body.code === 'string' ? body.code : '',
        }),
        result: `${passedCount}/${totalCount} milestones passed`,
        success: allPassed && hasReflection,
      },
    });

    return NextResponse.json({
      recorded: true,
      passedCount,
      totalCount,
      allPassed,
      hasReflection,
    });
  } catch (error) {
    return errorResponse('APPLY_RESULT_ERROR', error);
  }
}
