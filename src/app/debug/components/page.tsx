import Link from 'next/link';
import { notFound } from 'next/navigation';
import TeachingBlock, { type BlockProps } from '@/components/blocks';
import { getLocalChapterBySlug } from '@/lib/content-loader';
import { toPublicChapter } from '@/lib/public-chapter';
import type { Topic } from '@/types';

export default function ComponentsGalleryDebugPage() {
  if (process.env.NODE_ENV === 'production') {
    notFound();
  }

  const raw = getLocalChapterBySlug('02-component-gallery') as unknown as Topic | null;
  if (!raw) {
    notFound();
  }

  const chapter = toPublicChapter(raw);
  const understandBlocks = (chapter.understand?.blocks || []) as BlockProps[];
  const reinforceBlocks = (chapter.reinforce?.blocks || []) as BlockProps[];

  const allBlocks: Array<{ stage: 'UNDERSTAND' | 'REINFORCE'; block: BlockProps }> = [
    ...understandBlocks.map((block) => ({ stage: 'UNDERSTAND' as const, block })),
    ...reinforceBlocks.map((block) => ({ stage: 'REINFORCE' as const, block })),
  ];

  return (
    <main className="min-h-screen bg-slate-50 py-10 px-4 sm:px-8">
      <div className="max-w-4xl mx-auto space-y-10">
        <header className="bg-white border-3 border-brand-dark rounded-neo p-6 shadow-[8px_8px_0px_0px_#330C2F] flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <p className="text-[10px] font-black uppercase tracking-[0.25em] text-[#7B287D]">
              Dev Component Gallery
            </p>
            <h1 className="text-2xl sm:text-3xl font-heading font-black text-brand-dark tracking-tight">
              {chapter.title}
            </h1>
            <p className="text-xs font-bold text-brand-dark/60 mt-1">
              Rendering {allBlocks.length} blocks from{' '}
              <code className="font-code bg-slate-100 px-1.5 py-0.5 rounded">
                test-lab/chapters/02-component-gallery.json
              </code>
            </p>
          </div>
          <Link
            href="/chapters/02-component-gallery"
            className="px-4 py-2.5 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all text-center shrink-0"
          >
            Open Full Chapter →
          </Link>
        </header>

        <div className="space-y-8">
          {allBlocks.map(({ stage, block }, idx) => {
            const lens =
              block.data &&
              typeof block.data === 'object' &&
              !Array.isArray(block.data) &&
              typeof (block.data as { lens?: unknown }).lens === 'string'
                ? (block.data as { lens: string }).lens
                : null;

            return (
              <section
                key={block.id || idx}
                data-gallery-block={block.id || idx}
                className="bg-white/60 border-2 border-dashed border-brand-dark/20 rounded-neo p-4 sm:p-6"
              >
                <div className="flex flex-wrap items-center gap-2 mb-3 pb-2 border-b border-brand-dark/10">
                  <span className="px-2.5 py-1 bg-[#330C2F] text-white font-code text-xs font-bold rounded">
                    type: {block.type}
                  </span>
                  {lens && (
                    <span className="px-2.5 py-1 bg-[#7B287D] text-white font-code text-xs font-bold rounded">
                      lens: {lens}
                    </span>
                  )}
                  <span className="px-2 py-0.5 bg-[#F1D6FF] text-brand-dark font-code text-[11px] font-bold rounded border border-brand-dark/20">
                    id: {block.id}
                  </span>
                  <span className="ml-auto text-[10px] font-black uppercase tracking-widest text-brand-dark/40">
                    {stage}
                  </span>
                </div>
                <TeachingBlock block={block} chapterId={chapter._id} />
              </section>
            );
          })}
        </div>
      </div>
    </main>
  );
}
