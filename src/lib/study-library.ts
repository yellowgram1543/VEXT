import { getAllModules, getLocalChapterBySlug } from '@/lib/content-loader';
import type { GlossaryEntry } from '@/components/GlossaryContext';

export interface CompletedGlossaryItem {
  term: string;
  definition: string;
  latex?: string;
  chapterId: string;
  chapterSlug: string;
  chapterTitle: string;
  moduleTitle: string;
}

export interface CompletedFormulaItem {
  latex: string;
  label?: string;
  chapterId: string;
  chapterSlug: string;
  chapterTitle: string;
  source: 'summary' | 'formula-intuition';
}

export interface ModuleFormulaGroup {
  moduleId: string;
  moduleTitle: string;
  moduleOrder: number;
  formulas: CompletedFormulaItem[];
}

export function getCompletedGlossary(completedChapterIds: ReadonlySet<string>): CompletedGlossaryItem[] {
  const modules = getAllModules();
  const items: CompletedGlossaryItem[] = [];

  for (const mod of modules) {
    for (const chRef of mod.chapters || []) {
      if (!completedChapterIds.has(chRef._id)) continue;
      const ch = getLocalChapterBySlug(chRef.slug.current);
      if (!ch || !Array.isArray(ch.glossary)) continue;

      for (const entry of ch.glossary) {
        items.push({
          term: entry.term,
          definition: entry.definition,
          latex: entry.latex,
          chapterId: ch._id,
          chapterSlug: ch.slug.current,
          chapterTitle: ch.title,
          moduleTitle: mod.title,
        });
      }
    }
  }

  return items.sort((a, b) => a.term.localeCompare(b.term));
}

/**
 * Collects every glossary entry across all non-dev local chapters so any
 * chapter can fall back to earlier/other chapters' definitions for [[term]]
 * hover links while still preferring its own chapter-local definitions.
 */
export function getAllGlossaryEntries(): GlossaryEntry[] {
  const modules = getAllModules();
  const seen = new Set<string>();
  const entries: GlossaryEntry[] = [];

  for (const mod of modules) {
    if ((mod as { devOnly?: boolean }).devOnly) continue;
    for (const chRef of mod.chapters || []) {
      const ch = getLocalChapterBySlug(chRef.slug.current);
      if (!ch || !Array.isArray(ch.glossary)) continue;
      for (const entry of ch.glossary) {
        if (!entry?.term) continue;
        const key = entry.term.toLowerCase().trim();
        if (seen.has(key)) continue;
        seen.add(key);
        entries.push({
          term: entry.term,
          definition: entry.definition,
          latex: entry.latex,
        });
      }
    }
  }

  return entries;
}

export function getCompletedFormulasByModule(
  completedChapterIds: ReadonlySet<string>
): ModuleFormulaGroup[] {
  const modules = getAllModules();
  const groups: ModuleFormulaGroup[] = [];

  for (const mod of modules) {
    const formulas: CompletedFormulaItem[] = [];

    for (const chRef of mod.chapters || []) {
      if (!completedChapterIds.has(chRef._id)) continue;
      const ch = getLocalChapterBySlug(chRef.slug.current);
      if (!ch) continue;

      const blocks = [
        ...(ch.understand?.blocks ?? []),
        ...(ch.reinforce?.blocks ?? []),
      ] as Array<{ type?: string; title?: string; data?: Record<string, unknown> }>;

      for (const b of blocks) {
        if (b.type === 'summary' && b.data && Array.isArray(b.data.formulas)) {
          for (const f of b.data.formulas) {
            if (typeof f === 'string' && f.trim()) {
              formulas.push({
                latex: f.trim(),
                label: b.title || 'Summary Formula',
                chapterId: ch._id,
                chapterSlug: ch.slug.current,
                chapterTitle: ch.title,
                source: 'summary',
              });
            }
          }
        } else if (
          b.type === 'formula-intuition' &&
          b.data &&
          typeof b.data.formula === 'string' &&
          b.data.formula.trim()
        ) {
          formulas.push({
            latex: b.data.formula.trim(),
            label: b.title,
            chapterId: ch._id,
            chapterSlug: ch.slug.current,
            chapterTitle: ch.title,
            source: 'formula-intuition',
          });
        }
      }
    }

    if (formulas.length > 0) {
      groups.push({
        moduleId: mod._id,
        moduleTitle: mod.title,
        moduleOrder: mod.order,
        formulas,
      });
    }
  }

  return groups;
}
