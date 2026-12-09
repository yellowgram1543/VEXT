import { groq } from 'next-sanity';
import { getAllModules, getLocalChapterBySlug } from '@/lib/content-loader';
import { fetchSanity } from '@/lib/sanity';
import { QuizQuestion, questionsOrDemo } from '@/lib/quiz-grading';

/**
 * Server-side lookup of the quiz for a chapter id, so grading never relies
 * on answers or scores sent by the browser.
 */
export async function getQuizQuestionsForChapter(chapterId: string): Promise<QuizQuestion[] | null> {
  // 1. Local JSON content
  for (const m of getAllModules() as any[]) {
    const chapter = (m.chapters || []).find((c: any) => c._id === chapterId);
    if (chapter) {
      const full = getLocalChapterBySlug(chapter.slug.current) as any;
      if (!full) return null;
      return questionsOrDemo(full.quiz?.questions);
    }
  }

  // 2. Sanity (only when a project is configured)
  if (!process.env.NEXT_PUBLIC_SANITY_PROJECT_ID) return null;
  try {
    const doc = await fetchSanity<{ questions?: QuizQuestion[] } | null>(
      groq`*[_id == $id][0]{ "questions": coalesce(quiz.questions, test.questions) }`,
      { id: chapterId }
    );
    if (!doc) return null;
    return questionsOrDemo(doc.questions);
  } catch (e) {
    console.error(`Could not load quiz for ${chapterId} from Sanity:`, e);
    return null;
  }
}

/**
 * Server-side expected answer for a math practice question (local content only for now).
 */
export function getMathPracticeAnswer(chapterId: string, questionId: string): string | null {
  for (const m of getAllModules() as any[]) {
    const chapter = (m.chapters || []).find((c: any) => c._id === chapterId);
    if (!chapter) continue;
    const full = getLocalChapterBySlug(chapter.slug.current) as any;
    const ex = (full?.practice?.exercises || []).find((e: any) => e.tab === 'math' && e.id === questionId);
    return ex?.expected ?? null;
  }
  return null;
}
