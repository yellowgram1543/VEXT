import { groq } from 'next-sanity';
import { getChapterById } from '@/lib/content-loader';
import { fetchSanity } from '@/lib/sanity';
import { QuizQuestion, questionsOrDemo } from '@/lib/quiz-grading';

/**
 * Server-side lookup of the quiz for a chapter id, so grading never relies
 * on answers or scores sent by the browser.
 */
export async function getQuizQuestionsForChapter(chapterId: string): Promise<QuizQuestion[] | null> {
  // 1. Local JSON content
  const localChapter = getChapterById(chapterId);
  if (localChapter) {
    return questionsOrDemo(localChapter.quiz.questions as QuizQuestion[]);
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

/** Returns whether the chapter has an Apply stage (defaults to true for Sanity/unknown). */
export function chapterHasApply(chapterId: string): boolean {
  const localChapter = getChapterById(chapterId);
  return localChapter ? Boolean(localChapter.apply) : true;
}

/**
 * Server-side expected answer for a math practice question (local content only for now).
 */
export function getMathPracticeAnswer(chapterId: string, questionId: string): string | null {
  const localChapter = getChapterById(chapterId);
  if (!localChapter) return null;

  const ex = localChapter.practice.exercises.find((e) => e.tab === 'math' && e.id === questionId);
  return typeof ex?.expected === 'string' ? ex.expected : null;
}
