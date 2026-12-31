import Link from 'next/link'
import { notFound } from 'next/navigation'
import { Lock, ArrowLeft } from 'lucide-react'
import { fetchSanity } from '@/lib/sanity'
import { chapterBySlugQuery } from '@/lib/sanity.queries'
import { Topic } from '@/types'
import { prisma } from '@/lib/prisma'
import TopicFlow from '@/components/TopicFlow'
import { getSolvedPracticeIds, getTopicProgress } from '@/lib/learning-engine'
import { getCurrentUserId } from '@/lib/auth'
import { StageType } from '@prisma/client'
import { DevContentErrorsBanner } from '@/components/StatusBanners'
import { getAllModules, getLocalChapterBySlug } from '@/lib/content-loader'
import { toPublicChapter } from '@/lib/public-chapter'
import { getPrerequisiteChapter, isChapterLocked } from '@/lib/progress-utils'
import { getAllGlossaryEntries } from '@/lib/study-library'

export const dynamic = 'force-dynamic'

interface ChapterPageProps {
  params: Promise<{ slug: string }>
}

export default async function ChapterPage({ params }: ChapterPageProps) {
  const { slug } = await params
  
  // Local JSON first; Sanity only if the chapter is not found locally.
  let topic: Topic | null = getLocalChapterBySlug(slug) as Topic | null

  if (!topic && process.env.NEXT_PUBLIC_SANITY_PROJECT_ID) {
    topic = await fetchSanity<Topic>(chapterBySlugQuery, { slug }).catch((e) => {
      console.warn('Sanity unavailable:', e)
      return null
    })
  }

  if (!topic) {
    notFound()
  }

  // Check sequential chapter lock and fetch user's progress
  let initialHighestStage: StageType = StageType.UNDERSTAND
  let initialSolvedPracticeIds: string[] = []
  let lockedByTitle: string | null = null
  let lockedBySlug: string | undefined
  let dbUnreachable = false

  try {
    const userId = await getCurrentUserId()
    const allModules = getAllModules()
    const userProgress = await prisma.progress.findMany({
      where: { userId },
      select: { chapterId: true, completedAt: true },
    })

    if (isChapterLocked(topic._id, allModules, userProgress)) {
      const prereq = getPrerequisiteChapter(topic._id, allModules)
      lockedByTitle = prereq?.title ?? 'the previous chapter'
      lockedBySlug = prereq?.slug
    } else {
      const [progress, solvedIds] = await Promise.all([
        getTopicProgress(userId, topic._id),
        getSolvedPracticeIds(userId, topic._id),
      ])
      initialHighestStage = progress.highestStage
      initialSolvedPracticeIds = solvedIds
    }
  } catch (e) {
    dbUnreachable = true
    console.warn(`Database unreachable for ${topic._id}, starting at UNDERSTAND:`, e)
  }

  if (lockedByTitle) {
    return (
      <main className="min-h-screen bg-background flex items-center justify-center p-6">
        <div className="max-w-lg w-full bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[4px_4px_0px_0px_] space-y-6">
          <div className="w-16 h-16 mx-auto rounded-full bg-slate-100 border-3 border-brand-dark flex items-center justify-center">
            <Lock className="w-8 h-8 text-[#7B287D]" />
          </div>
          <div className="space-y-2">
            <p className="text-xs font-black uppercase tracking-[0.25em] text-brand-dark/40">
              Chapter Locked
            </p>
            <h1 className="text-3xl font-heading font-black uppercase tracking-tight text-brand-dark">
              {topic.title}
            </h1>
            <p className="text-sm font-bold text-brand-dark/70">
              Locked: finish <span className="text-[#7B287D]">{lockedByTitle}</span> first.
            </p>
          </div>
          <div className="flex flex-wrap justify-center gap-3 pt-2">
            {lockedBySlug && (
              <Link
                href={`/chapters/${lockedBySlug}`}
                className="px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all"
              >
                Go to {lockedByTitle}
              </Link>
            )}
            <Link
              href="/"
              className="px-6 py-3 bg-white text-brand-dark border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all flex items-center gap-2"
            >
              <ArrowLeft className="w-4 h-4" /> Back Home
            </Link>
          </div>
        </div>
      </main>
    )
  }

  const devContentErrors =
    process.env.NODE_ENV !== 'production' ? topic.validationErrors ?? [] : []
  const publicTopic = toPublicChapter(topic)
  const globalGlossary = getAllGlossaryEntries()

  return (
    <main className="min-h-screen bg-background animate-fade-in">
      <DevContentErrorsBanner errors={devContentErrors} />
      <TopicFlow
        topic={publicTopic}
        globalGlossary={globalGlossary}
        initialHighestStage={initialHighestStage}
        initialSolvedPracticeIds={initialSolvedPracticeIds}
        canResetDev={process.env.NODE_ENV !== 'production'}
        unlockAll={process.env.UNLOCK_ALL === 'true'}
      />
    </main>
  )
}
