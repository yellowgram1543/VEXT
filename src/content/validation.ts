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

const Point2DSchema = z.tuple([z.number(), z.number()]);

export const GeometryVisualizerDataSchema = z.object({
  vectors: z
    .array(
      z.object({
        x: z.number(),
        y: z.number(),
        label: z.string().optional(),
        color: z.string().optional(),
        width: z.number().positive().optional(),
      })
    )
    .optional(),
  points: z
    .array(
      z.object({
        x: z.number(),
        y: z.number(),
        label: z.string().optional(),
        color: z.string().optional(),
        radius: z.number().positive().optional(),
      })
    )
    .optional(),
  lines: z
    .array(
      z.object({
        m: z.number(),
        c: z.number(),
        label: z.string().optional(),
        color: z.string().optional(),
        width: z.number().positive().optional(),
        dashed: z.boolean().optional(),
      })
    )
    .optional(),
  polygons: z
    .array(
      z.object({
        points: z.array(Point2DSchema).min(2),
        color: z.string().optional(),
        fill: z.string().optional(),
        width: z.number().positive().optional(),
        label: z.string().optional(),
      })
    )
    .optional(),
  segments: z
    .array(
      z.object({
        from: Point2DSchema,
        to: Point2DSchema,
        color: z.string().optional(),
        dashed: z.boolean().optional(),
        width: z.number().positive().optional(),
        label: z.string().optional(),
      })
    )
    .optional(),
  circles: z
    .array(
      z.object({
        center: Point2DSchema,
        radius: z.number().positive(),
        color: z.string().optional(),
        dashed: z.boolean().optional(),
        fill: z.string().optional(),
        width: z.number().positive().optional(),
        label: z.string().optional(),
      })
    )
    .optional(),
  gridSize: z.number().positive().optional(),
  range: z
    .object({
      x: Point2DSchema,
      y: Point2DSchema,
    })
    .optional(),
  showGrid: z.boolean().optional(),
  xAxisLabel: z.string().optional(),
  yAxisLabel: z.string().optional(),
});

export const GridVisualizerDataSchema = z.object({
  rows: z.number().int().positive(),
  cols: z.number().int().positive(),
  cells: z.array(
    z.array(
      z.object({
        value: z.number(),
        label: z.string().optional(),
        color: z.string().optional(),
        highlight: z.boolean().optional(),
      })
    )
  ),
  showLabels: z.boolean().optional(),
  colorScale: z
    .object({
      min: z.number(),
      max: z.number(),
      startColor: z.string(),
      endColor: z.string(),
    })
    .optional(),
});

export const GraphVisualizerDataSchema = z.object({
  nodes: z.array(
    z.object({
      id: z.string().min(1),
      x: z.number(),
      y: z.number(),
      label: z.string().optional(),
      color: z.string().optional(),
      type: z.enum(['circle', 'rect']).optional(),
      size: z.number().positive().optional(),
      value: z.number().optional(),
    })
  ),
  edges: z
    .array(
      z.object({
        from: z.string().min(1),
        to: z.string().min(1),
        label: z.string().optional(),
        color: z.string().optional(),
        width: z.number().positive().optional(),
        opacity: z.number().min(0).max(1).optional(),
      })
    )
    .default([]),
  layout: z.enum(['manual', 'neural', 'tree']).optional(),
  viewBox: z
    .object({
      x: z.number(),
      y: z.number(),
      width: z.number().positive(),
      height: z.number().positive(),
    })
    .optional(),
});

const PipelineStepSchema = z.object({
  id: z.string().min(1),
  label: z.string().min(1),
  type: z.enum(['data', 'input', 'transform', 'process', 'model', 'eval', 'deploy', 'output']),
  description: z.string().optional(),
  status: z.enum(['pending', 'active', 'completed']).optional(),
});

export const PipelineVisualizerDataSchema = z
  .object({
    steps: z.array(PipelineStepSchema).optional(),
    nodes: z.array(PipelineStepSchema).optional(),
    edges: z
      .array(
        z.object({
          from: z.string().min(1),
          to: z.string().min(1),
          label: z.string().optional(),
        })
      )
      .optional(),
    dataShapes: z
      .record(z.string(), z.object({ label: z.string(), color: z.string().optional() }))
      .optional(),
    orientation: z.enum(['horizontal', 'vertical']).optional(),
  })
  .refine((d) => (d.steps && d.steps.length > 0) || (d.nodes && d.nodes.length > 0), {
    message: 'Pipeline visualizer requires non-empty steps or nodes',
  });

const ComparatorSideSchema = z.object({
  lens: z.enum(VISUALIZER_LENSES).optional(),
  name: z.enum(VISUALIZER_LENSES).optional(),
  type: z.enum(VISUALIZER_LENSES).optional(),
  data: z.unknown().optional(),
  visualizerData: z.unknown().optional(),
  config: z.unknown().optional(),
  title: z.string().optional(),
});

export const ComparatorVisualizerDataSchema = z
  .object({
    left: ComparatorSideSchema.optional(),
    right: ComparatorSideSchema.optional(),
    itemA: ComparatorSideSchema.optional(),
    itemB: ComparatorSideSchema.optional(),
    item1: ComparatorSideSchema.optional(),
    item2: ComparatorSideSchema.optional(),
    layout: z.enum(['horizontal', 'vertical']).optional(),
    syncScroll: z.boolean().optional(),
    insight: z.string().optional(),
    content: z.string().optional(),
  })
  .refine((d) => Boolean((d.left || d.itemA || d.item1) && (d.right || d.itemB || d.item2)), {
    message: 'Comparator visualizer requires both left (or itemA) and right (or itemB)',
  });

export const SimulatorVisualizerDataSchema = z.object({
  lens: z.enum(VISUALIZER_LENSES),
  frames: z.array(z.unknown()).min(1, 'Simulator requires at least 1 frame'),
  fps: z.number().positive().optional(),
  loop: z.boolean().optional(),
  autoPlay: z.boolean().optional(),
  title: z.string().optional(),
});

const PlaygroundControlSchema = z.object({
  id: z.string().min(1),
  label: z.string().min(1),
  type: z.enum(['slider', 'toggle', 'select']),
  min: z.number().optional(),
  max: z.number().optional(),
  step: z.number().positive().optional(),
  options: z
    .array(
      z.object({
        label: z.string(),
        value: z.union([z.string(), z.number(), z.boolean()]),
      })
    )
    .optional(),
  default: z.union([z.string(), z.number(), z.boolean()]),
  description: z.string().optional(),
});

export const PlaygroundVisualizerDataSchema = z.object({
  lens: z.enum(VISUALIZER_LENSES),
  controls: z.array(PlaygroundControlSchema).min(1),
  initialData: z.record(z.string(), z.unknown()),
  mapping: z.record(z.string(), z.string()),
  title: z.string().optional(),
});

export const SandboxVisualizerDataSchema = z.object({
  initialCode: z.string().optional(),
  language: z.string().optional(),
});

export const ProbabilityVisualizerDataSchema = z.object({
  mean: z.number().optional(),
  stdDev: z.number().positive().optional(),
});

const XYPointSchema = z.object({ x: z.number(), y: z.number() });

export const BoundaryVisualizerDataSchema = z.object({
  classA: z.array(XYPointSchema).optional(),
  classB: z.array(XYPointSchema).optional(),
  boundary: z.array(XYPointSchema).optional(),
  complexity: z.enum(['low', 'high']).optional(),
  seed: z.number().int().optional(),
  xAxisLabel: z.string().optional(),
  yAxisLabel: z.string().optional(),
});

export const LossVisualizerDataSchema = z.object({
  labels: z.array(z.union([z.string(), z.number()])),
  trainLoss: z.array(z.number()),
  valLoss: z.array(z.number()).optional(),
  xAxisLabel: z.string().optional(),
  yAxisLabel: z.string().optional(),
});

export const DistributionVisualizerDataSchema = z.object({
  labels: z.array(z.union([z.string(), z.number()])),
  values: z.array(z.number()),
  xAxisLabel: z.string().optional(),
  yAxisLabel: z.string().optional(),
});

const ImportanceItemSchema = z.object({
  feature: z.string().optional(),
  name: z.string().optional(),
  value: z.number().optional(),
  importance: z.number().optional(),
  impact: z.enum(['positive', 'negative', 'neutral']).optional(),
  description: z.string().optional(),
});

export const InterpreterVisualizerDataSchema = z.object({
  type: z.enum(['importance', 'force', 'saliency']).default('importance'),
  items: z.array(ImportanceItemSchema).optional(),
  features: z.array(ImportanceItemSchema).optional(),
  baseValue: z.number().optional(),
  prediction: z.number().optional(),
  grid: z.array(z.array(z.number())).optional(),
});

export const VISUALIZER_DATA_SCHEMAS: Record<(typeof VISUALIZER_LENSES)[number], z.ZodTypeAny> = {
  geometry: GeometryVisualizerDataSchema,
  grid: GridVisualizerDataSchema,
  graph: GraphVisualizerDataSchema,
  pipeline: PipelineVisualizerDataSchema,
  comparator: ComparatorVisualizerDataSchema,
  simulator: SimulatorVisualizerDataSchema,
  playground: PlaygroundVisualizerDataSchema,
  sandbox: SandboxVisualizerDataSchema,
  probability: ProbabilityVisualizerDataSchema,
  boundary: BoundaryVisualizerDataSchema,
  loss: LossVisualizerDataSchema,
  distribution: DistributionVisualizerDataSchema,
  interpreter: InterpreterVisualizerDataSchema,
};

function validateVisualizerPayload(
  lens: string,
  payload: unknown,
  pathPrefix: (string | number)[],
  ctx: z.RefinementCtx
) {
  const schema = VISUALIZER_DATA_SCHEMAS[lens as (typeof VISUALIZER_LENSES)[number]];
  if (!schema) return;
  const parsed = schema.safeParse(payload ?? {});
  if (!parsed.success) {
    for (const issue of parsed.error.issues) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: [...pathPrefix, ...issue.path],
        message: `[${lens}] ${issue.message}`,
      });
    }
  }
}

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
      const data = block.data as { lens?: unknown; visualizerData?: unknown } | undefined;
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
      } else {
        const payload = data.visualizerData !== undefined ? data.visualizerData : data;
        const prefix = data.visualizerData !== undefined ? ['data', 'visualizerData'] : ['data'];
        validateVisualizerPayload(data.lens, payload, prefix, ctx);
      }
    } else if (
      block.type === 'pipeline' ||
      block.type === 'comparator' ||
      block.type === 'simulation' ||
      block.type === 'concept-map' ||
      block.type === 'diagram'
    ) {
      const data = (block.data ?? {}) as { lens?: unknown; visualizerData?: unknown };
      const defaultLens =
        block.type === 'simulation'
          ? 'simulator'
          : block.type === 'concept-map'
            ? 'pipeline'
            : block.type === 'diagram'
              ? 'graph'
              : block.type;
      const lens = typeof data.lens === 'string' ? data.lens : defaultLens;
      if (!VISUALIZER_LENS_SET.has(lens)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['data', 'lens'],
          message: `Unknown visualizer lens "${lens}"`,
        });
      } else {
        const payload = data.visualizerData !== undefined ? data.visualizerData : data;
        const prefix = data.visualizerData !== undefined ? ['data', 'visualizerData'] : ['data'];
        validateVisualizerPayload(lens, payload, prefix, ctx);
      }
    } else if (block.type === 'formula-intuition' && block.data && typeof block.data === 'object') {
      const d = block.data as { symbols?: unknown };
      if (d.symbols !== undefined) {
        const res = z
          .array(z.object({ symbol: z.string().min(1), meaning: z.string().min(1) }))
          .safeParse(d.symbols);
        if (!res.success) {
          for (const issue of res.error.issues) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              path: ['data', 'symbols', ...issue.path],
              message: issue.message,
            });
          }
        }
      }
    } else if (block.type === 'prediction-prompt' && block.data && typeof block.data === 'object') {
      const d = block.data as { options?: unknown };
      if (d.options !== undefined) {
        const res = z.array(z.string().min(1)).min(2).safeParse(d.options);
        if (!res.success) {
          for (const issue of res.error.issues) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              path: ['data', 'options', ...issue.path],
              message: issue.message,
            });
          }
        }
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
