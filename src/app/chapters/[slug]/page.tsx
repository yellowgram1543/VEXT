import { notFound } from 'next/navigation'
import { fetchSanity } from '@/lib/sanity'
import { chapterBySlugQuery } from '@/lib/sanity.queries'
import { Topic } from '@/types'
import TopicFlow from '@/components/TopicFlow'
import { getSolvedPracticeIds, getTopicProgress } from '@/lib/learning-engine'
import { getCurrentUserId } from '@/lib/auth'
import { StageType } from '@prisma/client'
import { getLocalChapterBySlug } from '@/lib/content-loader'
import { toPublicChapter } from '@/lib/public-chapter'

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

  // Fetch or initialize this user's progress and update lastVisitedAt
  let initialHighestStage: StageType = StageType.UNDERSTAND
  let initialSolvedPracticeIds: string[] = []
  try {
    const userId = await getCurrentUserId()
    const [progress, solvedIds] = await Promise.all([
      getTopicProgress(userId, topic._id),
      getSolvedPracticeIds(userId, topic._id),
    ])
    initialHighestStage = progress.highestStage
    initialSolvedPracticeIds = solvedIds
  } catch (e) {
    console.warn(`Database unreachable for ${topic._id}, starting at UNDERSTAND:`, e)
  }

  const devContentErrors =
    process.env.NODE_ENV !== 'production' ? topic.validationErrors ?? [] : []
  const publicTopic = toPublicChapter(topic)

  return (
    <main className="min-h-screen bg-background animate-fade-in">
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
      />
    </main>
  )
}
