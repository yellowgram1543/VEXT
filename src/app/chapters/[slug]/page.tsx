import { notFound } from 'next/navigation'
import { fetchSanity } from '@/lib/sanity'
import { chapterBySlugQuery } from '@/lib/sanity.queries'
import { Topic } from '@/types'
import { prisma } from '@/lib/prisma'
import TopicFlow from '@/components/TopicFlow'
import { getTopicProgress } from '@/lib/learning-engine'
import { getCurrentUserId } from '@/lib/auth'
import { StageType } from '@prisma/client'

interface ChapterPageProps {
  params: Promise<{ slug: string }>
}

import { getLocalChapterBySlug } from '@/lib/content-loader'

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
  try {
    const userId = await getCurrentUserId()
    const progress = await getTopicProgress(userId, topic._id)
    initialHighestStage = progress.highestStage
  } catch (e) {
    console.warn(`Database unreachable for ${topic._id}, starting at UNDERSTAND:`, e)
  }

  return (
    <main className="min-h-screen bg-background animate-fade-in">
       <TopicFlow topic={topic} initialHighestStage={initialHighestStage} />
    </main>
  )
}
