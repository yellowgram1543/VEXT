import Link from 'next/link';
import { ArrowLeft, Sigma, ChevronRight } from 'lucide-react';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getCompletedFormulasByModule } from '@/lib/study-library';
import RichText from '@/components/RichText';

export const dynamic = 'force-dynamic';

export default async function FormulasPage() {
  const userId = await getCurrentUserId();
  const completedRows = await prisma.progress.findMany({
    where: { userId, NOT: { completedAt: null } },
    select: { chapterId: true },
  });
  const completedIds = new Set(completedRows.map((r) => r.chapterId));
  const groups = getCompletedFormulasByModule(completedIds);

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-5xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-[#7B287D]">
              <Sigma className="w-4 h-4" /> Reference Sheet
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Formula Sheet
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        {groups.length === 0 ? (
          <div className="bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[6px_6px_0px_0px_#330C2F] space-y-2">
            <p className="text-lg font-black text-brand-dark">No formulas unlocked yet</p>
            <p className="text-sm text-slate-600">
              Complete a chapter to collect its summary and intuition formulas here.
            </p>
          </div>
        ) : (
          <div className="space-y-8">
            {groups.map((group) => (
              <section key={group.moduleId} className="space-y-4">
                <h2 className="font-heading font-black text-xl uppercase text-brand-dark border-b-3 border-brand-dark pb-2">
                  Module {group.moduleOrder}: {group.moduleTitle}
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {group.formulas.map((item, idx) => (
                    <div
                      key={`${item.chapterId}-${idx}`}
                      className="bg-white border-3 border-brand-dark rounded-neo p-5 shadow-[5px_5px_0px_0px_#330C2F] flex flex-col justify-between gap-3"
                    >
                      <div className="space-y-2">
                        {item.label && (
                          <div className="text-[10px] font-black uppercase tracking-wider text-[#7B287D]">
                            <RichText text={item.label} />
                          </div>
                        )}
                        <div className="py-1 overflow-x-auto">
                          <RichText text={item.latex} block />
                        </div>
                      </div>
                      <div className="pt-2 border-t border-brand-dark/10 flex items-center justify-between text-[10px] font-black uppercase text-slate-500">
                        <span>{item.source}</span>
                        <Link
                          href={`/chapters/${item.chapterSlug}`}
                          className="text-[#7B287D] hover:underline flex items-center gap-0.5"
                        >
                          {item.chapterTitle} <ChevronRight className="w-3 h-3" />
                        </Link>
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            ))}
          </div>
        )}
      </div>
    </main>
  );
}
