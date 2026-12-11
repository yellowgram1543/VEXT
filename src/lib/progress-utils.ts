interface ChapterLike {
  _id?: string;
  id?: string;
  title?: string;
  slug?: { current?: string } | string;
}

interface ModuleLike {
  chapters?: ChapterLike[];
}

interface ProgressRecord {
  chapterId: string;
  completedAt?: Date | string | null;
}

export interface PrerequisiteChapter {
  id: string;
  title: string;
  slug?: string;
}

function getChapterId(c: ChapterLike): string {
  return c._id || c.id || '';
}

function getChapterSlug(c: ChapterLike): string | undefined {
  if (!c.slug) return undefined;
  return typeof c.slug === 'string' ? c.slug : c.slug.current;
}

/**
 * Returns the immediately preceding chapter in the same module, or null if this
 * chapter is the first in its module (or not found).
 */
export function getPrerequisiteChapter(
  chapterId: string,
  modules: ModuleLike[]
): PrerequisiteChapter | null {
  for (const mod of modules) {
    const chapters = mod.chapters || [];
    const idx = chapters.findIndex((c) => getChapterId(c) === chapterId);
    if (idx === -1) continue;
    if (idx === 0) return null;

    const prev = chapters[idx - 1];
    return {
      id: getChapterId(prev),
      title: prev.title || 'the previous chapter',
      slug: getChapterSlug(prev),
    };
  }
  return null;
}

/**
 * Shared logic to determine if a chapter is locked based on sequential completion.
 * - Within a module, chapter n is locked until chapter n - 1 has `completedAt`.
 * - The first chapter of each module is always open.
 * - Modules themselves are not locked.
 * - Set UNLOCK_ALL=true on the server (or pass unlockAll=true) to preview locked chapters.
 */
export function isChapterLocked(
  chapterId: string,
  modules: ModuleLike[],
  progressData: ProgressRecord[],
  unlockAll?: boolean
): boolean {
  if (unlockAll || process.env.UNLOCK_ALL === 'true') {
    return false;
  }

  const prereq = getPrerequisiteChapter(chapterId, modules);
  if (!prereq) return false;

  const prevProgress = progressData.find((p) => p.chapterId === prereq.id);
  return !prevProgress?.completedAt;
}
