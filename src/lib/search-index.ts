import { getAllModules, getLocalChapterBySlug } from '@/lib/content-loader';

export interface SearchDocument {
  id: string;
  kind: 'chapter' | 'block' | 'glossary' | 'summary';
  title: string;
  body: string;
  chapterTitle: string;
  moduleTitle: string;
  href: string;
}

export function buildSearchDocuments(): SearchDocument[] {
  const modules = getAllModules();
  const docs: SearchDocument[] = [];

  for (const mod of modules) {
    for (const chRef of mod.chapters || []) {
      const ch = getLocalChapterBySlug(chRef.slug.current);
      if (!ch) continue;
      const slug = ch.slug.current;

      docs.push({
        id: `ch:${ch._id}`,
        kind: 'chapter',
        title: ch.title,
        body: mod.description || '',
        chapterTitle: ch.title,
        moduleTitle: mod.title,
        href: `/chapters/${slug}`,
      });

      if (Array.isArray(ch.glossary)) {
        ch.glossary.forEach((g, idx) => {
          docs.push({
            id: `gl:${ch._id}:${idx}`,
            kind: 'glossary',
            title: g.term,
            body: g.definition,
            chapterTitle: ch.title,
            moduleTitle: mod.title,
            href: `/chapters/${slug}`,
          });
        });
      }

      const blocks = [
        ...(ch.understand?.blocks ?? []),
        ...(ch.reinforce?.blocks ?? []),
      ] as Array<{
        id?: string;
        type?: string;
        title?: string;
        data?: { label?: string; points?: string[] };
      }>;

      for (const b of blocks) {
        if (!b.id) continue;
        const blockTitle = b.title || (b.type === 'callout' ? b.data?.label : '');
        if (blockTitle) {
          docs.push({
            id: `blk:${ch._id}:${b.id}`,
            kind: 'block',
            title: blockTitle,
            body: b.type || '',
            chapterTitle: ch.title,
            moduleTitle: mod.title,
            href: `/chapters/${slug}#${b.id}`,
          });
        }

        if (b.type === 'summary' && Array.isArray(b.data?.points)) {
          b.data.points.forEach((pt, pIdx) => {
            docs.push({
              id: `sum:${ch._id}:${b.id}:${pIdx}`,
              kind: 'summary',
              title: b.title || 'Summary Point',
              body: pt,
              chapterTitle: ch.title,
              moduleTitle: mod.title,
              href: `/chapters/${slug}#${b.id}`,
            });
          });
        }
      }
    }
  }

  return docs;
}
