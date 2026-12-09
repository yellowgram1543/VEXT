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
import { getAllModules, getLocalChapterBySlug } from '@/lib/content-loader'
import { toPublicChapter } from '@/lib/public-chapter'
import { getPrerequisiteChapter, isChapterLocked } from '@/lib/progress-utils'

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
        <div className="max-w-lg w-full bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[12px_12px_0px_0px_#330C2F] space-y-6">
          <div className="w-16 h-16 mx-auto rounded-full bg-slate-100 border-3 border-brand-dark flex items-center justify-center">
            <Lock className="w-8 h-8 text-[#7B287D]" />
          </div>
          <div className="space-y-2">
            <p className="text-[10px] font-black uppercase tracking-[0.25em] text-brand-dark/40">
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

  return (
    <main className="min-h-screen bg-background animate-fade-in">
      {dbUnreachable && (
        <div role="status" className="mx-auto max-w-5xl mt-6 px-4">
          <div className="bg-amber-50 border-3 border-amber-600 rounded-neo px-4 py-3 text-xs font-black uppercase tracking-widest text-amber-950 shadow-[4px_4px_0px_0px_#92400e]">
            Progress can&apos;t be saved right now — database is unreachable.
          </div>
        </div>
      )}
      {devContentErrors.length > 0 && (
        <div
          role="alert"
          className="mx-auto max-w-5xl mt-6 px-4"
        >
          <div className="bg-red-50 border-3 border-red-600 rounded-neo p-5 shadow-[6px_6px_0px_0px_#991b1b] text-red-950">
            <p className="text-xs font-black uppercase tracking-widest text-red-700 mb-2">
              Content error ({devContentErrors.length}) — dev only
            </p>
            <ul className="list-disc pl-5 space-y-1 text-xs font-mono">
              {devContentErrors.map((err, i) => (
                <li key={i}>{err}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
      <TopicFlow
        topic={publicTopic}
        initialHighestStage={initialHighestStage}
        initialSolvedPracticeIds={initialSolvedPracticeIds}
        canResetDev={process.env.NODE_ENV !== 'production'}
      />
    </main>
  )
}
