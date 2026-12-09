import { ChapterSchema } from '@/content/validation';
import { getChapterContent, getModuleConfig } from './fs-utils';

/**
 * THE PROJECTOR'S FILM LOADER (Local Engine)
 * 
 * This service is responsible for:
 * 1. Loading local module configurations (config.json).
 * 2. Fetching chapter content (JSON films).
 * 3. Validating content against hardware specs.
 */

export function getAllModules() {
  // Scan for available modules. For now, we manually list 'demo'.
  // In the future, this could be a dynamic directory scan.
  // 'test-lab' is a fixture module with known answers (see docs/PHASE_1_PLATFORM_READINESS.md).
  // It is hidden in production unless NEXT_PUBLIC_SHOW_TEST_CONTENT=true.
  const moduleIds = ['demo', 'linear-algebra', 'test-lab'];
  const showDevOnly =
    process.env.NODE_ENV !== 'production' || process.env.NEXT_PUBLIC_SHOW_TEST_CONTENT === 'true';

  return moduleIds.map(id => {
    const config = getModuleConfig(id);
    if (!config) return null;
    if (config.devOnly && !showDevOnly) return null;

    return {
      ...config,
      _id: config.id,
      slug: { current: config.slug },
      chapters: (config.chapters || []).map((c: any) => ({
        ...c,
        _id: c.id,
        slug: { current: c.slug }
      }))
    };
  }).filter(Boolean);
}

export function getLocalChapterBySlug(chapterSlug: string) {
  const allModules = getAllModules();
  
  // Search for the chapter in all registered modules
  for (const m of allModules) {
    if (!m) continue;
    const chapterConfig = (m.chapters || []).find((c: any) => c.slug.current === chapterSlug);
    
    if (chapterConfig) {
      const rawContent = getChapterContent(m.id, chapterSlug);
      if (!rawContent) continue;

      // Validate the film before playing
      const result = ChapterSchema.safeParse(rawContent);
      if (!result.success) {
        console.error(`Film Validation Error [${chapterSlug}]:`, result.error.format());
      }

      const fullContent = rawContent as any;

      return {
        ...chapterConfig,
        _id: chapterConfig.id,
        _type: 'chapter',
        understand: {
          content: fullContent.stages?.understand?.content || [],
          blocks: fullContent.stages?.understand?.blocks || [],
          visualizer: fullContent.stages?.understand?.visualizer,
          visualizerData: fullContent.stages?.understand?.visualizerData
        },
        reinforce: {
          blocks: fullContent.stages?.reinforce?.blocks || [],
          practices: fullContent.stages?.reinforce?.practices || []
        },
        practice: {
          exercises: [
            ...(fullContent.stages?.practice?.tabs?.math?.questions || []).map((q: any) => ({
              ...q,
              tab: 'math',
              type: 'Calculation',
              label: 'Math Lab',
              iconName: 'calculator',
              instruction: q.question,
              hints: q.hint ? [q.hint] : [],
              solution: q.answer || 'Check your derivation.',
              expected: q.answer
            })),
            ...(fullContent.stages?.practice?.tabs?.coding?.questions || []).map((q: any) => ({
              ...q,
              tab: 'coding',
              type: 'Lab',
              label: 'Implementation',
              iconName: 'code',
              instruction: q.instruction,
              hints: q.hints || [],
              solution: q.solution,
              initialCode: q.initialCode
            })),
            ...(fullContent.stages?.practice?.tabs?.concept?.questions || []).map((q: any) => ({
              ...q,
              tab: 'concept',
              type: 'Insight',
              label: 'Concept Reflection',
              iconName: 'help',
              instruction: q.question,
              hints: q.hint ? [q.hint] : [],
              solution: q.explanation || 'Reflect on the core principle.',
              options: q.options,
              correctAnswer: q.correctAnswer
            }))
          ]
        },
        quiz: {
          questions: fullContent.stages?.quiz?.questions || []
        },
        apply: {
          instruction: fullContent.stages?.apply?.instruction || 'Implement the system.',
          milestones: fullContent.stages?.apply?.milestones || []
        }
      };
    }
  }

  return null;
}
