import Link from 'next/link';
import { ArrowLeft, BookMarked } from 'lucide-react';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getCompletedGlossary } from '@/lib/study-library';
import GlossaryExplorer from '@/components/GlossaryExplorer';

export const dynamic = 'force-dynamic';

export default async function GlossaryPage() {
  const userId = await getCurrentUserId();
  const completedRows = await prisma.progress.findMany({
    where: { userId, NOT: { completedAt: null } },
    select: { chapterId: true },
  });
  const completedIds = new Set(completedRows.map((r) => r.chapterId));
  const items = getCompletedGlossary(completedIds);

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-5xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-[#7B287D]">
              <BookMarked className="w-4 h-4" /> Unlocked Terms
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Glossary ({items.length})
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        <GlossaryExplorer items={items} />
      </div>
    </main>
  );
}
