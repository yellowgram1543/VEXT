import { fetchSanity } from '@/lib/sanity'
import { modulesQuery } from '@/lib/sanity.queries'
import { Module } from '@/types'
import { prisma } from '@/lib/prisma'
import { getCurrentUserId, GUEST_USER_ID } from '@/lib/auth'
import { getDueReviewCount } from '@/lib/review-queue'
import ModuleCard from '@/components/ModuleCard'
import CognitiveRadar from '@/components/CognitiveRadar'
import { CalendarClock, ChevronRight, Play } from 'lucide-react'
import Link from 'next/link'

import { getAllModules } from '@/lib/content-loader'
import { STAGE_LABELS } from '@/lib/constants'

export default async function Home() {
  let modules: Module[] = []
  let completedChapterIds: Set<string> = new Set()
  let activeProgress: any = null
  let mastery: any = null
  let error = false
  let userId: string | null = null
  let reviewsDue = 0

  try {
    const localModules = getAllModules();
    // Only use local modules for now to remove demo content
    modules = [...(localModules as any[])];
  } catch (e) {
    console.error('Error fetching modules:', e);
    error = true;
  }

  try {
    userId = await getCurrentUserId();
    const [progressData, latestProgress, dueCount] = await Promise.all([
      prisma.progress.findMany({
        where: { userId, NOT: { completedAt: null } },
        select: { chapterId: true }
      }),
      prisma.progress.findFirst({
        where: { userId },
        orderBy: { lastVisitedAt: 'desc' }
      }),
      getDueReviewCount(userId),
    ]);
    completedChapterIds = new Set(progressData.map(p => p.chapterId));
    activeProgress = latestProgress;
    reviewsDue = dueCount;
  } catch (e) {
    console.warn('Database unreachable, progress data unavailable:', e);
    // Fallback to empty progress
    completedChapterIds = new Set();
    activeProgress = null;
  }

  // Fetch mastery separately as it's non-critical and might fail if schema is out of sync
  try {
    mastery = await prisma.userMastery.findUnique({
      where: { userId: userId ?? GUEST_USER_ID }
    })
  } catch (e) {
    console.warn('Mastery data unavailable (likely database schema mismatch):', e)
    // mastery remains null, UI will show default profile
  }

  // Find the topic title for the active progress
  const activeTopic = modules.flatMap(m => m.chapters || []).find(c => c._id === activeProgress?.chapterId) || 
                      modules.flatMap(m => m.chapters || []).find(c => c.slug?.current && activeProgress?.chapterId);

  return (
    <main className="min-h-screen bg-background font-body py-8 md:py-10 animate-fade-in">
      <div className="wide-col space-y-8">
        <header className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div>
            <p className="font-heading font-bold uppercase text-secondary tracking-[0.12em] text-xs mb-1">
              Dashboard
            </p>
            <h1 className="text-[32px] leading-tight font-black text-brand-dark">
              ML Cognitive Coach
            </h1>
          </div>
        </header>

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-start">
          {/* Main Content Column: 2-column module grid (8/12 on >=1280px) */}
          <div className="xl:col-span-8 space-y-6 order-2 xl:order-1">
            <section className="space-y-5">
              <h2 className="text-[22px] font-black text-brand-dark">
                Learning Modules
              </h2>

              {error ? (
                <div className="p-6 bg-error-container border-3 border-brand-dark rounded-neo shadow-[4px_4px_0px_0px_#330C2F]">
                  <p className="text-on-error-container font-bold">Failed to load modules. Please try again later.</p>
                </div>
              ) : modules && modules.length > 0 ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {modules
                    .filter((m) => process.env.NODE_ENV !== 'production' || !(m as { devOnly?: boolean }).devOnly)
                    .map((module) => {
                      const totalChapters = module.chapterCount || module.chapters?.length || 0;
                      const completedCount = module.chapterIds 
                        ? module.chapterIds.filter(id => completedChapterIds.has(id)).length 
                        : (module.chapters || []).filter(ch => completedChapterIds.has(ch._id)).length;
                      
                      const progressPercentage = totalChapters > 0 ? (completedCount / totalChapters) * 100 : 0;

                      return (
                        <ModuleCard 
                          key={module._id}
                          module={module}
                          progressPercentage={progressPercentage}
                          completedCount={completedCount}
                          totalChapters={totalChapters}
                        />
                      );
                    })}
                </div>
              ) : (
                <p className="text-on-surface-variant italic">No modules found. Please check back later!</p>
              )}
            </section>
          </div>

          {/* Right Column (4/12 on >=1280px): Continue, Reviews Due, Global Profile */}
          <div className="xl:col-span-4 space-y-6 order-1 xl:order-2">
            {activeProgress && (
              <section className="bg-[#F1D6FF] border-3 border-brand-dark rounded-neo p-5 shadow-[4px_4px_0px_0px_#330C2F] space-y-4">
                <div className="flex items-start gap-3">
                  <div className="bg-white border-2 border-brand-dark p-2.5 rounded-full shrink-0">
                    <Play className="w-5 h-5 text-[#7B287D] fill-current" />
                  </div>
                  <div className="min-w-0">
                    <h2 className="text-xs font-black text-brand-dark/65 uppercase tracking-[0.12em] mb-0.5">
                      Continue where you left off
                    </h2>
                    <p className="text-lg font-black text-brand-dark leading-snug">
                      {activeTopic?.title || "Latest Topic"}
                    </p>
                    <p className="text-xs font-bold text-[#7B287D] mt-0.5">
                      Stage: {STAGE_LABELS[activeProgress.highestStage as keyof typeof STAGE_LABELS]}
                    </p>
                  </div>
                </div>
                <Link 
                  href={activeTopic?.slug?.current ? `/chapters/${activeTopic.slug.current}` : '#'}
                  className="w-full min-h-[44px] bg-white border-2 border-brand-dark px-4 py-2.5 rounded-neo font-heading font-black text-xs uppercase tracking-[0.12em] shadow-[3px_3px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all flex items-center justify-center gap-2"
                >
                  Resume chapter <ChevronRight className="w-4 h-4" />
                </Link>
              </section>
            )}

            <Link
              href="/review"
              className="bg-white border-3 border-brand-dark rounded-neo p-5 shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all flex items-center justify-between gap-3"
            >
              <div className="flex items-center gap-3">
                <div className="p-2.5 bg-[#F1D6FF] border-2 border-brand-dark rounded-neo shrink-0">
                  <CalendarClock className="w-5 h-5 text-[#7B287D]" />
                </div>
                <div>
                  <div className="text-lg font-heading font-black text-brand-dark leading-none">
                    {reviewsDue} review{reviewsDue === 1 ? '' : 's'} due
                  </div>
                  <div className="text-xs font-bold text-slate-500 mt-1">
                    Spaced Repetition
                  </div>
                </div>
              </div>
              <ChevronRight className="w-4 h-4 text-brand-dark shrink-0" />
            </Link>

            <div className="bg-white border-3 border-brand-dark p-5 sm:p-6 rounded-neo shadow-[4px_4px_0px_0px_#330C2F] flex flex-col items-center">
              <h3 className="font-heading font-black text-xs uppercase tracking-[0.12em] text-brand-dark/55 mb-4">
                Global Cognitive Profile
              </h3>
              <CognitiveRadar 
                size={240}
                data={[
                  { label: 'Theory', value: (mastery?.theoryScore || 0) / 100 },
                  { label: 'Numerical', value: (mastery?.numericalScore || 0) / 100 },
                  { label: 'Coding', value: (mastery?.codingScore || 0) / 100 },
                  { label: 'Practical', value: (mastery?.practicalScore || 0) / 100 },
                  { label: 'Intuition', value: (mastery?.intuitionScore || 0) / 100 },
                  { label: 'Arch', value: (mastery?.architectureScore || 0) / 100 },
                ]}
              />
              <div className="mt-6 pt-4 border-t border-brand-dark/10 w-full">
                <p className="text-xs font-medium text-brand-dark/70 leading-relaxed text-center">
                  Mastery increases by 5% for each passed quiz or completed practice cell.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}
