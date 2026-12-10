import Link from 'next/link';
import { ArrowLeft, AlertOctagon, ExternalLink, RotateCcw } from 'lucide-react';
import { getCurrentUserId } from '@/lib/auth';
import { getUserMistakesGrouped } from '@/lib/mistakes';
import RichText from '@/components/RichText';

export const dynamic = 'force-dynamic';

export default async function MistakesPage() {
  const userId = await getCurrentUserId();
  const { total, groups } = await getUserMistakesGrouped(userId);
  const dimensions = Object.keys(groups).sort();

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-5xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-rose-700">
              <AlertOctagon className="w-4 h-4" /> Mistake Log
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Missed Items ({total})
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        {total === 0 ? (
          <div className="bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[6px_6px_0px_0px_#330C2F] space-y-2">
            <p className="text-lg font-black text-brand-dark">Zero missed items recorded</p>
            <p className="text-sm text-slate-600">
              Incorrect answers from quizzes and interactive blocks are logged here by mastery
              dimension so you can revisit and retry them.
            </p>
          </div>
        ) : (
          <div className="space-y-8">
            {dimensions.map((dim) => (
              <section key={dim} className="space-y-3">
                <div className="flex items-center gap-2">
                  <span className="px-3 py-1 bg-[#7B287D] text-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase">
                    {dim}
                  </span>
                  <span className="text-xs font-bold text-slate-500">
                    {groups[dim].length} item{groups[dim].length === 1 ? '' : 's'}
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-3">
                  {groups[dim].map((item) => (
                    <div
                      key={item.key}
                      className="bg-white border-3 border-brand-dark rounded-neo p-5 shadow-[4px_4px_0px_0px_#330C2F] flex flex-col sm:flex-row sm:items-center justify-between gap-4"
                    >
                      <div className="space-y-1.5 min-w-0">
                        <div className="flex flex-wrap items-center gap-2 text-[10px] font-black uppercase text-slate-500">
                          <span>{item.chapterTitle}</span>
                          <span>·</span>
                          <span className="text-rose-700">{item.attempts} miss{item.attempts === 1 ? '' : 'es'}</span>
                        </div>
                        <div className="text-sm font-bold text-brand-dark leading-snug">
                          <RichText text={item.prompt} />
                        </div>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <Link
                          href={item.href}
                          className="px-3.5 py-2 bg-[#F1D6FF] text-brand-dark border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 hover:bg-[#7B287D] hover:text-white transition-colors"
                        >
                          <RotateCcw className="w-3.5 h-3.5" /> Retry
                          <ExternalLink className="w-3 h-3" />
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
