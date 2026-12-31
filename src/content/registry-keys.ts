/**
 * Plain TypeScript key lists for BlockRegistry and VisualizerRegistry.
 * Kept React-free so Node scripts and Zod validators can import them safely.
 */

export const BLOCK_TYPES = [
  'text',
  'mental-model',
  'pitfall',
  'analogy',
  'socratic-prompt',
  'worked-example',
  'visualizer',
  'story',
  'case-study',
  'think-aloud',
  'counterexample',
  'formula-intuition',
  'prediction-prompt',
  'comparison',
  'comparator',
  'pipeline',
  'concept-map',
  'diagram',
  'simulation',
  // Tier 1 blocks (B1-B10)
  'callout',
  'figure',
  'go-deeper',
  'summary',
  'quick-check',
  'runnable-code',
  'notebook-code',
  'fill-step',
  'spot-the-error',
  'flip-cards',
  'drag-order',
  // Tier 2 blocks (B11-B13)
  'matching',
  'code-trace',
  'explain-back',
] as const;

export type BlockType = (typeof BLOCK_TYPES)[number];

export const VISUALIZER_LENSES = [
  'geometry',
  'boundary',
  'graph',
  'grid',
  'simulator',
  'interpreter',
  'pipeline',
  'comparator',
  'playground',
  'sandbox',
  'probability',
  'loss',
  'distribution',
  // Tier 1 visualizers (V1-V3)
  'matrix-transform',
  'row-reduction',
  'unit-ball',
  // Tier 2 visualizers (V4-V7)
  'eigen-explorer',
  'function-plot',
  'gradient-field',
  'computation-graph',
  // Tier 3 visualizers (V8-V11)
  'bayes-box',
  'distribution-lab',
  'constraint-plot',
  'optimizer-race',
  // Tier 4 visualizers (V12-V17)
  'scatter-fit',
  'fit-lab',
  'threshold-slider',
  'boundary-painter',
  'tree-viewer',
  'cluster-animator',
  // Tier 5 visualizers (V18-V22)
  'nn-playground',
  'conv-stepper',
  'unroll-viewer',
  'attention-viewer',
  'tensor-shape',
] as const;

export type VisualizerLens = (typeof VISUALIZER_LENSES)[number];
