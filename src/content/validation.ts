import { z } from 'zod';
import { BLOCK_TYPES, VISUALIZER_LENSES } from './registry-keys';

/**
 * Strict Zod schemas describing the on-disk JSON format for modules and chapters.
 * Kept free of React and Node fs imports so it can be reused anywhere.
 */

export const DimensionSchema = z.enum([
  'Theory',
  'Numerical',
  'Coding',
  'Practical',
  'Intuition',
  'Arch',
]);

export const ModuleChapterRefSchema = z.object({
  id: z.string().min(1, 'Chapter id is required'),
  slug: z.string().min(1, 'Chapter slug is required'),
  title: z.string().min(1, 'Chapter title is required'),
});

export const ModuleConfigSchema = z.object({
  id: z.string().min(1, 'Module id is required'),
  slug: z.string().min(1, 'Module slug is required'),
  order: z.number().int('Module order must be an integer'),
  title: z.string().min(1, 'Module title is required'),
  description: z.string().optional(),
  devOnly: z.boolean().optional(),
  chapters: z.array(ModuleChapterRefSchema),
});

const QuizQuestionBase = {
  id: z.string().min(1, 'Question id is required'),
  question: z.string().min(1, 'Question text is required'),
  explanation: z.string().min(1, 'Explanation is required'),
  dimension: DimensionSchema.optional(),
  hint: z.string().optional(),
  code: z.string().optional(),
  image: z.string().optional(),
};

const makeChoiceQuestionSchema = <
  T extends 'mcq' | 'true-false' | 'debugging' | 'interpretation' | 'model-selection' | 'image-analysis',
>(
  typeLiteral: T
) =>
  z.object({
    ...QuizQuestionBase,
    type: z.literal(typeLiteral),
    options: z.array(z.string().min(1)).min(2, 'At least 2 options are required'),
    correctAnswer: z.number().int('correctAnswer must be an integer option index').nonnegative(),
  });

const NumericalQuestionSchema = z.object({
  ...QuizQuestionBase,
  type: z.literal('numerical'),
  correctAnswer: z.union([z.string().min(1), z.number()]),
  tolerance: z.number().nonnegative().optional(),
});

const makeRubricQuestionSchema = <T extends 'interview' | 'scenario'>(typeLiteral: T) =>
  z.object({
    ...QuizQuestionBase,
    type: z.literal(typeLiteral),
    correctAnswer: z.array(z.string().min(1)).min(2, 'At least 2 rubric points are required'),
  });

const OrderingQuestionSchema = z.object({
  ...QuizQuestionBase,
  type: z.literal('ordering'),
  items: z.array(z.string().min(1)).min(2, 'At least 2 items are required'),
  correctAnswer: z.array(z.number().int().nonnegative()).min(2),
});

const RawQuizQuestionSchema = z.discriminatedUnion('type', [
  makeChoiceQuestionSchema('mcq'),
  makeChoiceQuestionSchema('true-false'),
  makeChoiceQuestionSchema('debugging'),
  makeChoiceQuestionSchema('interpretation'),
  makeChoiceQuestionSchema('model-selection'),
  makeChoiceQuestionSchema('image-analysis'),
  NumericalQuestionSchema,
  makeRubricQuestionSchema('interview'),
  makeRubricQuestionSchema('scenario'),
  OrderingQuestionSchema,
]);

export const QuizQuestionSchema = RawQuizQuestionSchema.superRefine((q, ctx) => {
  if (
    q.type === 'mcq' ||
    q.type === 'true-false' ||
    q.type === 'debugging' ||
    q.type === 'interpretation' ||
    q.type === 'model-selection' ||
    q.type === 'image-analysis'
  ) {
    if (q.correctAnswer >= q.options.length) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctAnswer'],
        message: `correctAnswer (${q.correctAnswer}) is out of range for ${q.options.length} options (0..${q.options.length - 1})`,
      });
    }
  } else if (q.type === 'ordering') {
    const n = q.items.length;
    const seen = new Set(q.correctAnswer);
    const validPermutation =
      q.correctAnswer.length === n &&
      seen.size === n &&
      q.correctAnswer.every((idx) => idx >= 0 && idx < n);
    if (!validPermutation) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctAnswer'],
        message: `correctAnswer must be a permutation of indices 0..${n - 1}`,
      });
    }
  }
});

const VISUALIZER_LENS_SET = new Set<string>(VISUALIZER_LENSES);

export const BlockSchema = z
  .object({
    id: z.string().min(1, 'Block id is required'),
    type: z.enum(BLOCK_TYPES),
    title: z.string().optional(),
    content: z.unknown().optional(),
    data: z.unknown().optional(),
    meta: z
      .object({
        anchor: z.string().optional(),
        misconception: z.string().optional(),
        correction: z.string().optional(),
        scenario: z.string().optional(),
        insight: z.string().optional(),
      })
      .optional(),
  })
  .superRefine((block, ctx) => {
    if (block.type === 'visualizer') {
      const data = block.data as { lens?: unknown } | undefined;
      if (!data || typeof data !== 'object' || typeof data.lens !== 'string') {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['data', 'lens'],
          message: 'Visualizer block requires data.lens',
        });
      } else if (!VISUALIZER_LENS_SET.has(data.lens)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['data', 'lens'],
          message: `Unknown visualizer lens "${data.lens}". Expected one of: ${VISUALIZER_LENSES.join(', ')}`,
        });
      }
    }
  });

export const ReinforcePracticeSchema = z.object({
  id: z.string().min(1, 'Reinforce practice id is required'),
  instruction: z.string().min(1, 'Reinforce practice instruction is required'),
  solution: z.string().optional(),
  iconName: z.string().optional(),
});

export const PracticeMathQuestionSchema = z.object({
  id: z.string().min(1, 'Math question id is required'),
  type: z.string().optional(),
  question: z.string().min(1, 'Math question text is required'),
  answer: z.string().min(1, 'Math answer is required'),
  hint: z.string().optional(),
  tolerance: z.number().nonnegative().optional(),
});

export const PracticeCodingQuestionSchema = z.object({
  id: z.string().min(1, 'Coding question id is required'),
  type: z.string().optional(),
  instruction: z.string().min(1, 'Coding instruction is required'),
  initialCode: z.string().min(1, 'Coding initialCode is required'),
  solution: z.string().min(1, 'Coding solution is required'),
  tests: z.string().min(1, 'Coding tests are required'),
  expected: z.string().optional(),
  hints: z.array(z.string()).optional(),
});

export const PracticeConceptQuestionSchema = z
  .object({
    id: z.string().min(1, 'Concept question id is required'),
    question: z.string().min(1, 'Concept question text is required'),
    options: z.array(z.string().min(1)).min(2, 'At least 2 options are required'),
    correctAnswer: z.number().int('correctAnswer must be an integer option index').nonnegative(),
    explanation: z.string().optional(),
    hint: z.string().optional(),
  })
  .superRefine((q, ctx) => {
    if (q.correctAnswer >= q.options.length) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctAnswer'],
        message: `correctAnswer (${q.correctAnswer}) is out of range for ${q.options.length} options (0..${q.options.length - 1})`,
      });
    }
  });

export const MilestoneSchema = z.object({
  id: z.string().min(1, 'Milestone id is required'),
  title: z.string().min(1, 'Milestone title is required'),
  description: z.string().min(1, 'Milestone description is required'),
  tests: z.string().min(1).optional(),
});

export const ApplyStageSchema = z.object({
  instruction: z.string().min(1, 'Apply instruction is required'),
  initialCode: z.string().min(1).optional(),
  tests: z.string().min(1, 'Apply tests are required'),
  milestones: z.array(MilestoneSchema).min(1, 'At least 1 milestone is required'),
});

export const ChapterSchema = z
  .object({
    id: z.string().min(1, 'Chapter id is required'),
    slug: z.string().min(1, 'Chapter slug is required'),
    title: z.string().min(1, 'Chapter title is required'),
    stages: z.object({
      understand: z.object({
        content: z.array(z.unknown()).optional(),
        blocks: z.array(BlockSchema).min(1, 'Understand stage requires at least 1 block'),
        visualizer: z.string().optional(),
        visualizerData: z.unknown().optional(),
      }),
      reinforce: z
        .object({
          blocks: z.array(BlockSchema).optional(),
          practices: z.array(ReinforcePracticeSchema).optional(),
        })
        .optional(),
      practice: z
        .object({
          tabs: z
            .object({
              math: z.object({ questions: z.array(PracticeMathQuestionSchema) }).optional(),
              coding: z.object({ questions: z.array(PracticeCodingQuestionSchema) }).optional(),
              concept: z.object({ questions: z.array(PracticeConceptQuestionSchema) }).optional(),
            })
            .optional(),
        })
        .optional(),
      quiz: z.object({
        questions: z.array(QuizQuestionSchema).min(1, 'Quiz requires at least 1 question'),
      }),
      apply: ApplyStageSchema,
    }),
  })
  .superRefine((chapter, ctx) => {
    const seen = new Map<string, string>();
    const register = (id: string, pathSegments: (string | number)[]) => {
      const pathStr = pathSegments.join('.');
      const prev = seen.get(id);
      if (prev) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: pathSegments,
          message: `Duplicate id "${id}" (already used at ${prev})`,
        });
      } else {
        seen.set(id, pathStr);
      }
    };

    chapter.stages.understand.blocks.forEach((b, i) =>
      register(b.id, ['stages', 'understand', 'blocks', i, 'id'])
    );
    chapter.stages.reinforce?.blocks?.forEach((b, i) =>
      register(b.id, ['stages', 'reinforce', 'blocks', i, 'id'])
    );
    chapter.stages.reinforce?.practices?.forEach((p, i) =>
      register(p.id, ['stages', 'reinforce', 'practices', i, 'id'])
    );
    chapter.stages.practice?.tabs?.math?.questions.forEach((q, i) =>
      register(q.id, ['stages', 'practice', 'tabs', 'math', 'questions', i, 'id'])
    );
    chapter.stages.practice?.tabs?.coding?.questions.forEach((q, i) =>
      register(q.id, ['stages', 'practice', 'tabs', 'coding', 'questions', i, 'id'])
    );
    chapter.stages.practice?.tabs?.concept?.questions.forEach((q, i) =>
      register(q.id, ['stages', 'practice', 'tabs', 'concept', 'questions', i, 'id'])
    );
    chapter.stages.quiz.questions.forEach((q, i) =>
      register(q.id, ['stages', 'quiz', 'questions', i, 'id'])
    );
    chapter.stages.apply.milestones.forEach((m, i) =>
      register(m.id, ['stages', 'apply', 'milestones', i, 'id'])
    );
  });

export type ValidatedModuleConfig = z.infer<typeof ModuleConfigSchema>;
export type ValidatedChapter = z.infer<typeof ChapterSchema>;

export function formatZodIssue(issue: z.ZodIssue): string {
  const fieldPath = issue.path.length > 0 ? issue.path.join('.') : '<root>';
  return `${fieldPath}: ${issue.message}`;
}

export function formatZodErrors(error: z.ZodError): string[] {
  return error.issues.map(formatZodIssue);
}
