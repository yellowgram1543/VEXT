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
  part: z.enum(['A', 'B', 'C', 'D', 'E', 'F']).optional(),
  code: z.string().min(1).optional(),
  title: z.string().min(1, 'Module title is required'),
  description: z.string().optional(),
  devOnly: z.boolean().optional(),
  prerequisites: z.array(z.string().min(1)).optional(),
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

const MultiSelectQuestionSchema = z.object({
  ...QuizQuestionBase,
  type: z.literal('multi-select'),
  options: z.array(z.string().min(1)).min(2, 'At least 2 options are required'),
  correctAnswer: z.array(z.number().int().nonnegative()).min(1, 'At least 1 correct option is required'),
});

const MatrixQuestionSchema = z.object({
  ...QuizQuestionBase,
  type: z.literal('matrix'),
  rows: z.number().int().positive('rows must be a positive integer'),
  cols: z.number().int().positive('cols must be a positive integer'),
  correctAnswer: z
    .array(z.array(z.union([z.number(), z.string().min(1)])).min(1))
    .min(1),
  tolerance: z.number().nonnegative().optional(),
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
  MultiSelectQuestionSchema,
  MatrixQuestionSchema,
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
  } else if (q.type === 'multi-select') {
    const n = q.options.length;
    const invalid = q.correctAnswer.some((idx) => idx < 0 || idx >= n);
    if (invalid) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctAnswer'],
        message: `All correctAnswer indices must be within 0..${n - 1}`,
      });
    }
  } else if (q.type === 'matrix') {
    if (
      q.correctAnswer.length !== q.rows ||
      q.correctAnswer.some((row) => row.length !== q.cols)
    ) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctAnswer'],
        message: `correctAnswer must be a ${q.rows}x${q.cols} matrix`,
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
        directed: z.boolean().optional(),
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

const Matrix2x2Schema = z.tuple([
  z.tuple([z.number(), z.number()]),
  z.tuple([z.number(), z.number()]),
]);

export const MatrixTransformVisualizerDataSchema = z.object({
  matrix: Matrix2x2Schema,
  editable: z.boolean().optional(),
  show: z.array(z.enum(['grid', 'basis', 'unit-square', 'determinant'])).optional(),
  vectors: z
    .array(
      z.object({
        x: z.number(),
        y: z.number(),
        label: z.string().optional(),
        color: z.string().optional(),
      })
    )
    .optional(),
  animate: z.boolean().optional(),
  presets: z
    .array(
      z.object({
        label: z.string().min(1),
        matrix: Matrix2x2Schema,
      })
    )
    .optional(),
  instructions: z.string().optional(),
});

const RowOpSchema = z.discriminatedUnion('op', [
  z.object({
    op: z.literal('scale'),
    row: z.number().int().nonnegative(),
    factor: z.union([z.string().min(1), z.number()]),
  }),
  z.object({
    op: z.literal('add'),
    target: z.number().int().nonnegative(),
    source: z.number().int().nonnegative(),
    factor: z.union([z.string().min(1), z.number()]),
  }),
  z.object({
    op: z.literal('swap'),
    a: z.number().int().nonnegative(),
    b: z.number().int().nonnegative(),
  }),
]);

export const RowReductionVisualizerDataSchema = z.object({
  matrix: z.array(z.array(z.union([z.number(), z.string().min(1)])).min(1)).min(1),
  augmented: z.boolean().optional(),
  mode: z.enum(['guided', 'free']).optional(),
  steps: z.array(RowOpSchema).optional(),
  instructions: z.string().optional(),
});

export const UnitBallVisualizerDataSchema = z.object({
  norms: z.array(z.enum(['1', '2', 'inf'])).optional(),
  pSlider: z.boolean().optional(),
  vector: z
    .object({
      x: z.number(),
      y: z.number(),
      draggable: z.boolean().optional(),
    })
    .optional(),
  showContours: z.boolean().optional(),
  instructions: z.string().optional(),
});

export const EigenExplorerVisualizerDataSchema = z.object({
  matrix: Matrix2x2Schema,
  editable: z.boolean().optional(),
  showEigenvectors: z.enum(['always', 'on-request', 'never']).optional(),
  instructions: z.string().optional(),
});

export const FunctionPlotVisualizerDataSchema = z.object({
  x: z.object({ min: z.number(), max: z.number(), label: z.string().optional() }),
  y: z.object({ min: z.number(), max: z.number(), label: z.string().optional() }),
  params: z
    .array(
      z.object({
        name: z.string().min(1),
        min: z.number(),
        max: z.number(),
        step: z.number().positive().optional(),
        value: z.number(),
        label: z.string().optional(),
      })
    )
    .optional(),
  functions: z
    .array(
      z.object({
        expr: z.string().min(1),
        label: z.string().optional(),
        color: z.string().optional(),
        dashed: z.boolean().optional(),
      })
    )
    .min(1),
  points: z
    .array(
      z.object({
        x: z.union([z.number(), z.string().min(1)]),
        y: z.union([z.number(), z.string().min(1)]),
        label: z.string().optional(),
        color: z.string().optional(),
      })
    )
    .optional(),
  taylor: z
    .object({
      expr: z.string().min(1),
      at: z.union([z.number(), z.string().min(1)]),
      maxOrder: z.number().int().min(1).max(10),
    })
    .nullable()
    .optional(),
  shadeBetween: z
    .object({
      f: z.number().int().nonnegative(),
      from: z.union([z.number(), z.string().min(1)]),
      to: z.union([z.number(), z.string().min(1)]),
    })
    .nullable()
    .optional(),
  instructions: z.string().optional(),
});

export const GradientFieldVisualizerDataSchema = z.object({
  expr: z.string().min(1),
  range: z
    .object({
      x: Point2DSchema,
      y: Point2DSchema,
    })
    .optional(),
  show: z.array(z.enum(['contours', 'arrows'])).optional(),
  probe: z
    .object({
      x: z.number(),
      y: z.number(),
      draggable: z.boolean().optional(),
    })
    .optional(),
  instructions: z.string().optional(),
});

export const ComputationGraphVisualizerDataSchema = z.object({
  nodes: z
    .array(
      z.object({
        id: z.string().min(1),
        op: z.enum([
          'input',
          'add',
          'sub',
          'mul',
          'div',
          'pow',
          'exp',
          'log',
          'sin',
          'cos',
          'relu',
          'sigmoid',
          'tanh',
          'square',
        ]),
        value: z.number().optional(),
        inputs: z.array(z.string().min(1)).optional(),
        label: z.string().optional(),
      })
    )
    .min(1),
  mode: z.enum(['forward-then-backward', 'interactive']).optional(),
  instructions: z.string().optional(),
});

export const BayesBoxVisualizerDataSchema = z.object({
  hypothesis: z.string().min(1),
  evidence: z.string().min(1),
  prior: z.number().min(0).max(1),
  likelihood: z.number().min(0).max(1),
  falsePositive: z.number().min(0).max(1),
  editable: z.boolean().optional(),
  population: z.number().positive().optional(),
  instructions: z.string().optional(),
});

export const DistributionLabVisualizerDataSchema = z.object({
  distribution: z.enum([
    'bernoulli',
    'binomial',
    'uniform',
    'normal',
    'exponential',
    'poisson',
    'beta',
    'normal2d',
  ]),
  params: z.record(z.string(), z.unknown()).optional(),
  editable: z.array(z.string().min(1)).optional(),
  sample: z
    .object({
      enabled: z.boolean().optional(),
      maxN: z.number().int().positive().optional(),
      seed: z.number().int().optional(),
    })
    .optional(),
  show: z.array(z.enum(['pdf', 'cdf', 'histogram', 'mean'])).optional(),
  clt: z.boolean().optional(),
  instructions: z.string().optional(),
});

export const ConstraintPlotVisualizerDataSchema = z.object({
  objective: z.string().min(1),
  constraint: z.string().min(1),
  range: z
    .object({
      x: Point2DSchema,
      y: Point2DSchema,
    })
    .optional(),
  showGradients: z.boolean().optional(),
  instructions: z.string().optional(),
});

export const OptimizerRaceVisualizerDataSchema = z.object({
  surface: z.string().min(1).optional(),
  expr: z.string().min(1).optional(),
  range: z
    .object({
      x: Point2DSchema,
      y: Point2DSchema,
    })
    .optional(),
  start: Point2DSchema,
  optimizers: z
    .array(
      z.object({
        type: z.enum(['gd', 'momentum', 'adam']),
        lr: z.number().positive(),
        beta: z.number().min(0).max(0.9999).optional(),
        beta1: z.number().min(0).max(0.9999).optional(),
        beta2: z.number().min(0).max(0.99999).optional(),
        eps: z.number().positive().optional(),
        label: z.string().optional(),
        color: z.string().optional(),
      })
    )
    .min(1),
  steps: z.number().int().positive().optional(),
  editable: z.array(z.enum(['lr', 'beta', 'sgdNoise'])).optional(),
  sgdNoise: z.number().nonnegative().optional(),
  seed: z.number().int().optional(),
  instructions: z.string().optional(),
});

export const ScatterFitVisualizerDataSchema = z.object({
  points: z.array(Point2DSchema).min(2),
  fit: z.enum(['linear']).optional(),
  showResiduals: z.boolean().optional(),
  draggablePoints: z.boolean().optional(),
  manualLine: z
    .object({
      enabled: z.boolean().optional(),
      w: z.number().optional(),
      b: z.number().optional(),
    })
    .optional(),
  instructions: z.string().optional(),
});

export const FitLabVisualizerDataSchema = z.object({
  trueFunction: z.string().min(1),
  noise: z.number().nonnegative().optional(),
  n: z.number().int().min(4).optional(),
  seed: z.number().int().optional(),
  degree: z
    .object({
      min: z.number().int().min(1).optional(),
      max: z.number().int().max(18).optional(),
      value: z.number().int().min(1).optional(),
    })
    .optional(),
  regularization: z
    .object({
      enabled: z.boolean().optional(),
      type: z.enum(['ridge']).optional(),
      lambda: z.number().nonnegative().optional(),
    })
    .optional(),
  showErrorCurve: z.boolean().optional(),
  instructions: z.string().optional(),
});

export const ThresholdSliderVisualizerDataSchema = z.object({
  scores: z.union([
    z.object({
      positive: z.array(z.number().min(0).max(1)).min(1),
      negative: z.array(z.number().min(0).max(1)).min(1),
    }),
    z.object({
      generate: z.object({
        nPos: z.number().int().positive(),
        nNeg: z.number().int().positive(),
        separation: z.number(),
        seed: z.number().int().optional(),
      }),
    }),
  ]),
  threshold: z.number().min(0).max(1).optional(),
  show: z.array(z.enum(['histogram', 'confusion', 'metrics', 'roc'])).optional(),
  instructions: z.string().optional(),
});

export const BoundaryPainterVisualizerDataSchema = z.object({
  dataset: z.enum(['blobs', 'moons', 'circles', 'xor', 'custom']),
  points: z.array(z.tuple([z.number(), z.number(), z.number()])).optional(),
  seed: z.number().int().optional(),
  models: z.array(z.enum(['logistic', 'knn', 'svm-rbf', 'tree'])).min(1).optional(),
  params: z
    .object({
      knn: z.object({ k: z.number().int().positive().optional() }).optional(),
      'svm-rbf': z
        .object({ C: z.number().positive().optional(), gamma: z.number().positive().optional() })
        .optional(),
      tree: z.object({ maxDepth: z.number().int().positive().optional() }).optional(),
    })
    .optional(),
  allowDrawing: z.boolean().optional(),
  instructions: z.string().optional(),
});

const DecisionTreeNodeSchema: z.ZodTypeAny = z.lazy(() =>
  z.object({
    leaf: z.boolean().optional(),
    feature: z.string().min(1).optional(),
    threshold: z.number().optional(),
    gini: z.number().min(0).max(1).optional(),
    samples: z.number().int().nonnegative().optional(),
    class: z.union([z.string(), z.number()]).optional(),
    value: z.array(z.number()).optional(),
    left: DecisionTreeNodeSchema.optional(),
    right: DecisionTreeNodeSchema.optional(),
  })
);

export const TreeViewerVisualizerDataSchema = z.object({
  tree: DecisionTreeNodeSchema,
  predict: z.record(z.string(), z.number()).optional(),
  instructions: z.string().optional(),
});

export const ClusterAnimatorVisualizerDataSchema = z.object({
  algorithm: z.enum(['kmeans', 'gmm-em']),
  k: z.number().int().min(2).max(6),
  dataset: z.enum(['blobs', 'anisotropic', 'circles', 'moons', 'varied']),
  seed: z.number().int().optional(),
  init: z.enum(['random', 'kmeans++']).optional(),
  showInertia: z.boolean().optional(),
  instructions: z.string().optional(),
});

export const NnPlaygroundVisualizerDataSchema = z.object({
  dataset: z.enum(['blobs', 'moons', 'circles', 'xor']),
  hiddenLayers: z.array(z.number().int().min(1).max(8)).min(1).max(4).optional(),
  activation: z.enum(['tanh', 'relu', 'sigmoid']).optional(),
  learningRate: z.number().positive().optional(),
  editable: z.array(z.enum(['hiddenLayers', 'activation', 'learningRate'])).optional(),
  seed: z.number().int().optional(),
  instructions: z.string().optional(),
});

export const ConvStepperVisualizerDataSchema = z
  .object({
    input: z.array(z.array(z.number()).min(1)).min(1).optional(),
    image: z.string().min(1).optional(),
    kernel: z.array(z.array(z.number()).min(1)).min(1),
    stride: z.number().int().min(1).max(4).optional(),
    padding: z.number().int().min(0).max(3).optional(),
    editable: z.array(z.enum(['kernel', 'stride', 'padding'])).optional(),
    presets: z
      .array(z.enum(['edge-vertical', 'edge-horizontal', 'blur', 'sharpen']))
      .optional(),
    instructions: z.string().optional(),
  })
  .superRefine((d, ctx) => {
    if (!d.input && !d.image) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['input'],
        message: 'conv-stepper requires either numeric `input` grid or `image` path',
      });
    }
  });

export const UnrollViewerVisualizerDataSchema = z.object({
  cell: z.enum(['rnn', 'lstm', 'gru']),
  sequence: z.array(z.string().min(1)).min(2),
  showGradients: z.boolean().optional(),
  instructions: z.string().optional(),
});

const AttentionMatrixSchema = z.array(z.array(z.number().min(0).max(1)).min(1)).min(1);

export const AttentionViewerVisualizerDataSchema = z
  .object({
    tokens: z.array(z.string().min(1)).min(2),
    weights: AttentionMatrixSchema.optional(),
    heads: z.array(AttentionMatrixSchema).min(1).nullable().optional(),
    causalMask: z.boolean().optional(),
    instructions: z.string().optional(),
  })
  .superRefine((d, ctx) => {
    const matrices: Array<{ mat: number[][]; path: (string | number)[] }> = [];
    if (d.weights) matrices.push({ mat: d.weights, path: ['weights'] });
    if (Array.isArray(d.heads)) {
      d.heads.forEach((h, idx) => matrices.push({ mat: h, path: ['heads', idx] }));
    }
    if (matrices.length === 0) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['weights'],
        message: 'attention-viewer requires `weights` or `heads`',
      });
      return;
    }
    const n = d.tokens.length;
    for (const { mat, path } of matrices) {
      if (mat.length !== n) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path,
          message: `Attention matrix has ${mat.length} rows, expected ${n}`,
        });
        continue;
      }
      for (let r = 0; r < n; r += 1) {
        if (mat[r].length !== n) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: [...path, r],
            message: `Attention row ${r} has ${mat[r].length} columns, expected ${n}`,
          });
          continue;
        }
        const sum = mat[r].reduce((a, b) => a + b, 0);
        if (Math.abs(sum - 1) > 0.02) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: [...path, r],
            message: `Attention row ${r} sums to ${sum.toFixed(4)}, expected 1.0 (±0.02)`,
          });
        }
      }
    }
  });

export const TensorShapeVisualizerDataSchema = z.object({
  steps: z
    .array(
      z.object({
        label: z.string().min(1),
        shape: z.array(z.number().int().positive()).min(1),
      })
    )
    .min(1),
  quiz: z
    .array(
      z.object({
        atStep: z.number().int().nonnegative(),
        answer: z.array(z.number().int().positive()).min(1),
      })
    )
    .optional(),
  instructions: z.string().optional(),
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
  'matrix-transform': MatrixTransformVisualizerDataSchema,
  'row-reduction': RowReductionVisualizerDataSchema,
  'unit-ball': UnitBallVisualizerDataSchema,
  'eigen-explorer': EigenExplorerVisualizerDataSchema,
  'function-plot': FunctionPlotVisualizerDataSchema,
  'gradient-field': GradientFieldVisualizerDataSchema,
  'computation-graph': ComputationGraphVisualizerDataSchema,
  'bayes-box': BayesBoxVisualizerDataSchema,
  'distribution-lab': DistributionLabVisualizerDataSchema,
  'constraint-plot': ConstraintPlotVisualizerDataSchema,
  'optimizer-race': OptimizerRaceVisualizerDataSchema,
  'scatter-fit': ScatterFitVisualizerDataSchema,
  'fit-lab': FitLabVisualizerDataSchema,
  'threshold-slider': ThresholdSliderVisualizerDataSchema,
  'boundary-painter': BoundaryPainterVisualizerDataSchema,
  'tree-viewer': TreeViewerVisualizerDataSchema,
  'cluster-animator': ClusterAnimatorVisualizerDataSchema,
  'nn-playground': NnPlaygroundVisualizerDataSchema,
  'conv-stepper': ConvStepperVisualizerDataSchema,
  'unroll-viewer': UnrollViewerVisualizerDataSchema,
  'attention-viewer': AttentionViewerVisualizerDataSchema,
  'tensor-shape': TensorShapeVisualizerDataSchema,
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

const CalloutBlockDataSchema = z.object({
  variant: z.enum(['definition', 'theorem', 'lemma', 'example', 'note', 'warning', 'key-idea']),
  label: z.string().min(1),
  body: z.string().min(1),
  proof: z.string().optional(),
});

const FigureBlockDataSchema = z.object({
  src: z
    .string()
    .min(1)
    .refine((s) => s.startsWith('/content/'), {
      message: 'Figure src must be a local path starting with "/content/" (no external URLs)',
    }),
  alt: z.string().min(1, 'Figure alt text is required'),
  caption: z.string().optional(),
  credit: z.string().optional(),
  maxWidth: z.number().positive().optional(),
});

const SummaryBlockDataSchema = z.object({
  points: z.array(z.string().min(1)).min(1, 'Summary requires at least 1 point'),
  formulas: z.array(z.string().min(1)).optional(),
});

const NumericMatrixSchema = z.array(z.array(z.union([z.number(), z.string().min(1)])).min(1)).min(1);

const QuickCheckBlockDataSchema = z
  .object({
    question: z.string().min(1),
    format: z.enum(['numeric', 'choice', 'multi', 'matrix']),
    options: z.array(z.string().min(1)).optional(),
    rows: z.number().int().positive().optional(),
    cols: z.number().int().positive().optional(),
    answer: z.unknown(),
    tolerance: z.number().nonnegative().optional(),
    explanation: z.string().optional(),
  })
  .superRefine((d, ctx) => {
    if (d.format === 'numeric') {
      if (typeof d.answer !== 'string' && typeof d.answer !== 'number') {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['answer'],
          message: 'numeric quick-check requires string or number answer',
        });
      }
    } else if (d.format === 'choice') {
      if (!d.options || d.options.length < 2) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['options'],
          message: 'choice quick-check requires at least 2 options',
        });
      } else if (
        typeof d.answer !== 'number' ||
        !Number.isInteger(d.answer) ||
        d.answer < 0 ||
        d.answer >= d.options.length
      ) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['answer'],
          message: `choice quick-check answer must be an integer index 0..${d.options.length - 1}`,
        });
      }
    } else if (d.format === 'multi') {
      if (!d.options || d.options.length < 2) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['options'],
          message: 'multi quick-check requires at least 2 options',
        });
      } else if (
        !Array.isArray(d.answer) ||
        d.answer.length === 0 ||
        !d.answer.every(
          (idx) =>
            typeof idx === 'number' &&
            Number.isInteger(idx) &&
            idx >= 0 &&
            idx < d.options!.length
        )
      ) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['answer'],
          message: 'multi quick-check answer must be a non-empty array of valid option indices',
        });
      }
    } else if (d.format === 'matrix') {
      if (!NumericMatrixSchema.safeParse(d.answer).success) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['answer'],
          message: 'matrix quick-check answer must be a non-empty 2D numeric array',
        });
      }
    }
  });

const RunnableCodeBlockDataSchema = z.object({
  code: z.string().min(1),
  editable: z.boolean().optional(),
  packages: z
    .array(z.enum(['numpy', 'scipy', 'scikit-learn', 'pandas', 'matplotlib']))
    .optional(),
  expectedOutput: z.string().optional(),
});

// Code that can't run in the browser (PyTorch, JAX): shown with its real output, and run in a notebook.
const NotebookCodeBlockDataSchema = z.object({
  code: z.string().min(1),
  output: z.string().min(1),
  notebook: z.string().regex(/^notebooks\/[a-z0-9-]+\.ipynb$/, 'Must be a file such as notebooks/c3-1-name.ipynb'),
  cell: z.string().min(1),
  ask: z.string().min(1).optional(),
});

const FillStepBlockDataSchema = z.object({
  steps: z
    .array(
      z.object({
        content: z.string().optional(),
        blank: z.boolean().optional(),
        prompt: z.string().optional(),
        format: z.enum(['numeric', 'choice', 'expression', 'matrix']).optional(),
        options: z.array(z.string().min(1)).optional(),
        rows: z.number().int().positive().optional(),
        cols: z.number().int().positive().optional(),
        answer: z.unknown().optional(),
        tolerance: z.number().nonnegative().optional(),
      })
    )
    .min(1),
  explanation: z.string().optional(),
});

const SpotTheErrorBlockDataSchema = z
  .object({
    mode: z.enum(['math', 'code']),
    lines: z.array(z.string().min(1)).min(2),
    errorLine: z.number().int().nonnegative(),
    explanation: z.string().min(1),
  })
  .superRefine((d, ctx) => {
    if (d.errorLine >= d.lines.length) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['errorLine'],
        message: `errorLine (${d.errorLine}) must be within 0..${d.lines.length - 1}`,
      });
    }
  });

const FlipCardsBlockDataSchema = z.object({
  cards: z
    .array(z.object({ front: z.string().min(1), back: z.string().min(1) }))
    .min(1, 'flip-cards requires at least 1 card'),
  shuffle: z.boolean().optional(),
});

const DragOrderBlockDataSchema = z
  .object({
    items: z.array(z.string().min(1)).min(2),
    correctOrder: z.array(z.number().int().nonnegative()).min(2),
    explanation: z.string().optional(),
  })
  .superRefine((d, ctx) => {
    const n = d.items.length;
    const seen = new Set(d.correctOrder);
    const valid =
      d.correctOrder.length === n &&
      seen.size === n &&
      d.correctOrder.every((idx) => idx >= 0 && idx < n);
    if (!valid) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctOrder'],
        message: `correctOrder must be a permutation of 0..${n - 1}`,
      });
    }
  });

const MatchingBlockDataSchema = z
  .object({
    left: z.array(z.string().min(1)).min(2),
    right: z.array(z.string().min(1)).min(2),
    correctPairs: z.array(z.tuple([z.number().int().nonnegative(), z.number().int().nonnegative()])).min(2),
    explanation: z.string().optional(),
  })
  .superRefine((d, ctx) => {
    if (d.left.length !== d.right.length || d.correctPairs.length !== d.left.length) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['correctPairs'],
        message: 'matching requires left, right, and correctPairs to have the same length',
      });
      return;
    }
    const seenL = new Set<number>();
    const seenR = new Set<number>();
    for (const [l, r] of d.correctPairs) {
      if (l >= d.left.length || r >= d.right.length || seenL.has(l) || seenR.has(r)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['correctPairs'],
          message: 'correctPairs must form a one-to-one mapping between left and right indices',
        });
        return;
      }
      seenL.add(l);
      seenR.add(r);
    }
  });

const CodeTraceBlockDataSchema = z.object({
  code: z.string().min(1),
  trace: z
    .array(
      z.object({
        line: z.number().int().positive(),
        vars: z.record(z.string(), z.unknown()),
        note: z.string().optional(),
      })
    )
    .min(1),
  predict: z
    .array(
      z.object({
        atStep: z.number().int().nonnegative(),
        variable: z.string().min(1),
        answer: z.union([z.string().min(1), z.number()]),
        tolerance: z.number().nonnegative().optional(),
      })
    )
    .optional(),
});

const ExplainBackBlockDataSchema = z.object({
  prompt: z.string().min(1),
  minChars: z.number().int().nonnegative().optional(),
  modelAnswer: z.string().min(1),
  rubric: z.array(z.string().min(1)).min(1),
});

function forwardZodIssues(
  res: { success: boolean; error?: z.ZodError },
  prefix: (string | number)[],
  ctx: z.RefinementCtx
) {
  if (res.success || !res.error) return;
  for (const issue of res.error.issues) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: [...prefix, ...issue.path],
      message: issue.message,
    });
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
        forwardZodIssues(
          z.array(z.object({ symbol: z.string().min(1), meaning: z.string().min(1) })).safeParse(d.symbols),
          ['data', 'symbols'],
          ctx
        );
      }
    } else if (block.type === 'prediction-prompt' && block.data && typeof block.data === 'object') {
      const d = block.data as { options?: unknown };
      if (d.options !== undefined) {
        forwardZodIssues(
          z.array(z.string().min(1)).min(2).safeParse(d.options),
          ['data', 'options'],
          ctx
        );
      }
    } else if (block.type === 'callout') {
      forwardZodIssues(CalloutBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'figure') {
      forwardZodIssues(FigureBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'go-deeper') {
      const d = (block.data ?? {}) as { level?: unknown; blocks?: unknown };
      if (d.level !== undefined && d.level !== 'optional' && d.level !== 'advanced') {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['data', 'level'],
          message: 'go-deeper data.level must be "optional" or "advanced"',
        });
      }
      if (d.blocks !== undefined) {
        if (!Array.isArray(d.blocks)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['data', 'blocks'],
            message: 'go-deeper data.blocks must be an array of blocks',
          });
        } else {
          d.blocks.forEach((nested, idx) => {
            if (
              nested &&
              typeof nested === 'object' &&
              (nested as { type?: unknown }).type === 'go-deeper'
            ) {
              ctx.addIssue({
                code: z.ZodIssueCode.custom,
                path: ['data', 'blocks', idx, 'type'],
                message: 'Nested go-deeper blocks are not allowed (max 1 level of nesting)',
              });
              return;
            }
            forwardZodIssues(BlockSchema.safeParse(nested), ['data', 'blocks', idx], ctx);
          });
        }
      }
    } else if (block.type === 'summary') {
      forwardZodIssues(SummaryBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'quick-check') {
      forwardZodIssues(QuickCheckBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'runnable-code') {
      forwardZodIssues(RunnableCodeBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'notebook-code') {
      forwardZodIssues(NotebookCodeBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'fill-step') {
      forwardZodIssues(FillStepBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'spot-the-error') {
      forwardZodIssues(SpotTheErrorBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'flip-cards') {
      forwardZodIssues(FlipCardsBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'drag-order') {
      forwardZodIssues(DragOrderBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'matching') {
      forwardZodIssues(MatchingBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'code-trace') {
      forwardZodIssues(CodeTraceBlockDataSchema.safeParse(block.data), ['data'], ctx);
    } else if (block.type === 'explain-back') {
      forwardZodIssues(ExplainBackBlockDataSchema.safeParse(block.data), ['data'], ctx);
    }
  });

export const ReinforcePracticeSchema = z.object({
  id: z.string().min(1, 'Reinforce practice id is required'),
  instruction: z.string().min(1, 'Reinforce practice instruction is required'),
  solution: z.string().optional(),
  iconName: z.string().optional(),
});

export const PracticeMathQuestionSchema = z
  .object({
    id: z.string().min(1, 'Math question id is required'),
    type: z.string().optional(),
    question: z.string().min(1, 'Math question text is required'),
    answer: z.union([z.string().min(1, 'Math answer is required'), NumericMatrixSchema]),
    rows: z.number().int().positive().optional(),
    cols: z.number().int().positive().optional(),
    variables: z.array(z.string().min(1)).optional(),
    hint: z.string().optional(),
    tolerance: z.number().nonnegative().optional(),
  })
  .superRefine((q, ctx) => {
    if (q.type === 'math-matrix' || Array.isArray(q.answer)) {
      if (!Array.isArray(q.answer)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['answer'],
          message: 'math-matrix requires a 2D numeric array answer',
        });
        return;
      }
      const rows = q.rows ?? q.answer.length;
      const cols = q.cols ?? q.answer[0]?.length ?? 0;
      if (q.answer.length !== rows || q.answer.some((r) => r.length !== cols)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['answer'],
          message: `math-matrix answer must have dimensions ${rows}x${cols}`,
        });
      }
    }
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

export const GlossaryEntrySchema = z.object({
  term: z.string().min(1, 'Glossary term is required'),
  definition: z.string().min(1, 'Glossary definition is required'),
  latex: z.string().optional(),
});

export const ChapterSchema = z
  .object({
    id: z.string().min(1, 'Chapter id is required'),
    slug: z.string().min(1, 'Chapter slug is required'),
    title: z.string().min(1, 'Chapter title is required'),
    glossary: z.array(GlossaryEntrySchema).optional(),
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
      apply: ApplyStageSchema.optional(),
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
    (chapter.stages.apply?.milestones ?? []).forEach((m, i) =>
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
