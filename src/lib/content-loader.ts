import { ChapterSchema, formatZodErrors } from '@/content/validation';
import {
  shuffleBlockOptions,
  shuffleConceptQuestion,
  shuffleQuizQuestion,
} from '@/lib/option-shuffle';
import {
  getChapterContent,
  getModuleConfig,
  listModuleDirs,
  type RawChapterRef,
  type RawModuleConfig,
} from './fs-utils';

/**
 * THE PROJECTOR'S FILM LOADER (Local Engine)
 *
 * This service is responsible for:
 * 1. Discovering local module configurations (src/content/modules/*\/config.json).
 * 2. Fetching chapter content (JSON films).
 * 3. Validating content against hardware specs.
 */

export interface LoadedChapterRef extends Omit<RawChapterRef, 'slug'> {
  _id: string;
  slug: { current: string };
}

export interface LoadedModule extends Omit<RawModuleConfig, 'slug' | 'chapters'> {
  _id: string;
  dirName: string;
  slug: { current: string };
  chapters: LoadedChapterRef[];
}

export interface LoadedExercise {
  id: string;
  tab: 'math' | 'coding' | 'concept';
  type: string;
  label: string;
  iconName: string;
  instruction: string;
  hints: string[];
  solution: string;
  expected?: string | Array<Array<number | string>>;
  rows?: number;
  cols?: number;
  variables?: string[];
  tolerance?: number;
  initialCode?: string;
  tests?: string;
  options?: string[];
  correctAnswer?: number;
  [key: string]: unknown;
}

interface RawPracticeQuestion {
  id?: string;
  type?: string;
  question?: string;
  instruction?: string;
  hint?: string;
  hints?: string[];
  answer?: string | Array<Array<number | string>>;
  rows?: number;
  cols?: number;
  variables?: string[];
  tolerance?: number;
  solution?: string;
  initialCode?: string;
  tests?: string;
  explanation?: string;
  options?: string[];
  correctAnswer?: number;
  [key: string]: unknown;
}

interface RawChapterStages {
  understand?: {
    content?: unknown[];
    blocks?: unknown[];
    visualizer?: unknown;
    visualizerData?: unknown;
  };
  reinforce?: {
    blocks?: unknown[];
    practices?: unknown[];
  };
  practice?: {
    tabs?: {
      math?: { questions?: RawPracticeQuestion[] };
      coding?: { questions?: RawPracticeQuestion[] };
      concept?: { questions?: RawPracticeQuestion[] };
    };
  };
  quiz?: {
    questions?: unknown[];
  };
  apply?: {
    instruction?: string;
    initialCode?: string;
    tests?: string;
    milestones?: unknown[];
  };
}

export function getAllModules(): LoadedModule[] {
  const moduleDirs = listModuleDirs();
  const showDevOnly =
    process.env.NODE_ENV !== 'production' || process.env.NEXT_PUBLIC_SHOW_TEST_CONTENT === 'true';

  const modules: LoadedModule[] = [];

  for (const dirName of moduleDirs) {
    const config = getModuleConfig(dirName);
    if (!config) continue;
    if (config.devOnly && !showDevOnly) continue;

    modules.push({
      ...config,
      _id: config.id,
      dirName,
      slug: { current: config.slug },
      chapters: (config.chapters || []).map((c) => ({
        ...c,
        _id: c.id,
        slug: { current: c.slug },
      })),
    });
  }

  return modules.sort((a, b) => {
    const orderDiff = (a.order ?? Number.MAX_SAFE_INTEGER) - (b.order ?? Number.MAX_SAFE_INTEGER);
    if (orderDiff !== 0) return orderDiff;
    return a.id.localeCompare(b.id);
  });
}

function hydrateChapter(moduleDir: string, chapterConfig: LoadedChapterRef) {
  const chapterSlug = chapterConfig.slug.current;
  const chapterId = chapterConfig.id;
  const rawContent = getChapterContent(moduleDir, chapterSlug);
  if (!rawContent) return null;

  const result = ChapterSchema.safeParse(rawContent);
  const validationErrors = result.success ? [] : formatZodErrors(result.error);
  if (!result.success) {
    console.error(`Film Validation Error [${chapterSlug}]:`, validationErrors);
  }

  const stages = (rawContent.stages ?? {}) as RawChapterStages;

  const exercises: LoadedExercise[] = [
    ...(stages.practice?.tabs?.math?.questions || []).map((q) => ({
      ...q,
      id: String(q.id ?? ''),
      tab: 'math' as const,
      type:
        q.type === 'math-matrix'
          ? 'math-matrix'
          : q.type === 'math-expression'
            ? 'math-expression'
            : 'Calculation',
      label: 'Math Lab',
      iconName: 'calculator',
      instruction: q.question || '',
      hints: q.hint ? [q.hint] : [],
      solution:
        typeof q.answer === 'string'
          ? q.answer
          : Array.isArray(q.answer)
            ? JSON.stringify(q.answer)
            : 'Check your derivation.',
      expected: q.answer,
      rows: q.rows,
      cols: q.cols,
      variables: q.variables,
      tolerance: q.tolerance,
    })),
    ...(stages.practice?.tabs?.coding?.questions || []).map((q) => ({
      ...q,
      id: String(q.id ?? ''),
      tab: 'coding' as const,
      type: 'Lab',
      label: 'Implementation',
      iconName: 'code',
      instruction: q.instruction || '',
      hints: q.hints || [],
      solution: q.solution || '',
      initialCode: q.initialCode,
      tests: q.tests,
    })),
    ...(stages.practice?.tabs?.concept?.questions || [])
      .map((q) => shuffleConceptQuestion(q, chapterId))
      .map((q) => ({
        ...q,
        id: String(q.id ?? ''),
        tab: 'concept' as const,
        type: 'Insight',
        label: 'Concept Reflection',
        iconName: 'help',
        instruction: q.question || '',
        hints: q.hint ? [q.hint] : [],
        solution: q.explanation || 'Reflect on the core principle.',
        options: q.options,
        correctAnswer: q.correctAnswer,
      })),
  ];

  return {
    ...chapterConfig,
    _id: chapterConfig.id,
    _type: 'chapter' as const,
    glossary: Array.isArray(rawContent.glossary) ? rawContent.glossary : undefined,
    understand: {
      content: stages.understand?.content || [],
      blocks: (stages.understand?.blocks || []).map((b) => shuffleBlockOptions(b, chapterId)),
      visualizer: stages.understand?.visualizer,
      visualizerData: stages.understand?.visualizerData,
    },
    reinforce: {
      blocks: (stages.reinforce?.blocks || []).map((b) => shuffleBlockOptions(b, chapterId)),
      practices: stages.reinforce?.practices || [],
    },
    practice: {
      exercises,
    },
    quiz: {
      questions: (stages.quiz?.questions || []).map((q) => shuffleQuizQuestion(q, chapterId)),
    },
    apply: stages.apply
      ? {
          instruction: stages.apply.instruction || 'Implement the system.',
          initialCode: stages.apply.initialCode,
          tests: stages.apply.tests,
          milestones: stages.apply.milestones || [],
        }
      : undefined,
    validationErrors,
  };
}

export function getLocalChapterBySlug(chapterSlug: string) {
  for (const m of getAllModules()) {
    const chapterConfig = m.chapters.find((c) => c.slug.current === chapterSlug);
    if (!chapterConfig) continue;

    const hydrated = hydrateChapter(m.dirName, chapterConfig);
    if (hydrated) return hydrated;
  }

  return null;
}

export function getChapterById(chapterId: string) {
  for (const m of getAllModules()) {
    const chapterConfig = m.chapters.find((c) => c._id === chapterId || c.id === chapterId);
    if (!chapterConfig) continue;

    const hydrated = hydrateChapter(m.dirName, chapterConfig);
    if (hydrated) return hydrated;
  }

  return null;
}
