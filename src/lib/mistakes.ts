import { prisma } from '@/lib/prisma';
import { getChapterById } from '@/lib/content-loader';
import type { BlockLike } from '@/lib/block-grading';

export interface MistakeEntry {
  key: string;
  chapterId: string;
  chapterSlug: string;
  chapterTitle: string;
  itemId: string;
  kind: 'quiz' | 'block' | 'practice-math' | 'practice-concept';
  dimension: string;
  prompt: string;
  attempts: number;
  lastMissedAt: string;
  href: string;
}

function findBlock(blocks: unknown[] | undefined, blockId: string): BlockLike | null {
  if (!Array.isArray(blocks)) return null;
  for (const raw of blocks) {
    if (!raw || typeof raw !== 'object') continue;
    const b = raw as BlockLike;
    if (b.id === blockId) return b;
    if (b.type === 'go-deeper' && b.data && typeof b.data === 'object') {
      const found = findBlock((b.data as { blocks?: unknown[] }).blocks, blockId);
      if (found) return found;
    }
  }
  return null;
}

export async function getUserMistakesGrouped(userId: string): Promise<{
  total: number;
  groups: Record<string, MistakeEntry[]>;
}> {
  const rows = await prisma.submission.findMany({
    where: { userId, success: false },
    orderBy: { createdAt: 'desc' },
    take: 250,
  });

  const byKey = new Map<string, MistakeEntry>();

  for (const row of rows) {
    let parsed: { kind?: string; questionId?: string; blockType?: string } = {};
    try {
      parsed = JSON.parse(row.content) as {
        kind?: string;
        questionId?: string;
        blockType?: string;
      };
    } catch {
      continue;
    }

    const kind = parsed.kind;
    const itemId = parsed.questionId;
    if (!itemId || !kind) continue;
    if (
      kind !== 'quiz' &&
      kind !== 'block' &&
      kind !== 'practice-math' &&
      kind !== 'practice-concept'
    ) {
      continue;
    }

    const key = `${row.topicId}::${kind}::${itemId}`;
    const existing = byKey.get(key);
    if (existing) {
      existing.attempts += 1;
      continue;
    }

    const chapter = getChapterById(row.topicId);
    if (!chapter) continue;

    let prompt = itemId;
    let dimension = 'General';

    if (kind === 'quiz') {
      const questions = (chapter.quiz?.questions || []) as Array<{
        id?: string;
        question?: string;
        dimension?: string;
      }>;
      const q = questions.find((x) => x.id === itemId);
      if (q) {
        prompt = q.question || itemId;
        dimension = q.dimension || 'Theory';
      }
    } else if (kind === 'block') {
      const block =
        findBlock(chapter.understand?.blocks, itemId) ??
        findBlock(chapter.reinforce?.blocks, itemId);
      if (block) {
        const d = (block.data ?? {}) as Record<string, unknown>;
        prompt =
          (typeof d.question === 'string' && d.question) ||
          (typeof d.prompt === 'string' && d.prompt) ||
          (typeof block.title === 'string' && block.title) ||
          itemId;
        dimension = block.type === 'code-trace' ? 'Coding' : 'Intuition';
      }
    } else if (kind === 'practice-math' || kind === 'practice-concept') {
      const ex = (chapter.practice?.exercises || []).find((e) => e.id === itemId);
      if (ex) {
        prompt = ex.instruction || itemId;
        dimension = kind === 'practice-math' ? 'Numerical' : 'Theory';
      }
    }

    byKey.set(key, {
      key,
      chapterId: row.topicId,
      chapterSlug: chapter.slug.current,
      chapterTitle: chapter.title,
      itemId,
      kind,
      dimension,
      prompt,
      attempts: 1,
      lastMissedAt: row.createdAt.toISOString(),
      href: `/chapters/${chapter.slug.current}#${itemId}`,
    });
  }

  const groups: Record<string, MistakeEntry[]> = {};
  for (const entry of byKey.values()) {
    if (!groups[entry.dimension]) groups[entry.dimension] = [];
    groups[entry.dimension].push(entry);
  }

  return { total: byKey.size, groups };
}
