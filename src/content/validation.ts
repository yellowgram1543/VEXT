import { z } from 'zod';

/**
 * Zod schemas for validating our "Film" (Content) before the "Projector" (UI) plays it.
 */

export const MilestoneSchema = z.object({
  id: z.string(),
  title: z.string(),
  description: z.string(),
});

export const ExerciseSchema = z.object({
  id: z.string(),
  tab: z.enum(['coding', 'math', 'concept']),
  type: z.string(),
  label: z.string(),
  instruction: z.string(),
  iconName: z.string().optional(),
  hints: z.array(z.string()),
  solution: z.string(),
  expected: z.string(),
  initialCode: z.string().optional(),
  // Socratic/Rubric fields
  scenario: z.string().optional(),
  observation: z.string().optional(),
  why: z.string().optional(),
  commonMistake: z.string().optional(),
  realWorldImplication: z.string().optional(),
  mentalModel: z.string().optional(),
  checklist: z.array(z.string()).optional(),
});

export const QuizQuestionSchema = z.object({
  id: z.string(),
  type: z.string(), // Use string for flexibility across all QuestionType unions
  question: z.string(),
  options: z.array(z.string()).optional(),
  correctAnswer: z.any(),
  explanation: z.string(),
  hint: z.string().optional(),
  dimension: z.string().optional(),
  image: z.string().optional(),
  code: z.string().optional(),
});

export const BlockSchema = z.object({
  id: z.string().optional(),
  type: z.string(), // Use string to allow all registered blocks
  title: z.string().optional(),
  content: z.any().optional(), // Can be text, JSON data, or markdown
  data: z.any().optional(),    // Used for visualizers or structured data
  meta: z.object({
    anchor: z.string().optional(),
    misconception: z.string().optional(),
    correction: z.string().optional(),
    scenario: z.string().optional(),
    insight: z.string().optional(),
  }).optional(),
});

export const ChapterSchema = z.object({
  id: z.string(),
  slug: z.string(),
  title: z.string(),
  stages: z.object({
    understand: z.object({
      content: z.array(z.any()).optional(), // Legacy support
      blocks: z.array(BlockSchema).optional(), // New Block Registry support
      visualizer: z.string().optional(),
      visualizerData: z.any().optional(),
    }),
    reinforce: z.object({
      blocks: z.array(BlockSchema).optional(),
      practices: z.array(z.any()).optional(),
    }).optional(),
    practice: z.object({
      tabs: z.object({
        coding: z.object({ questions: z.array(z.any()) }).optional(),
        math: z.object({ questions: z.array(z.any()) }).optional(),
        concept: z.object({ questions: z.array(z.any()) }).optional(),
      }).optional(),
      exercises: z.array(ExerciseSchema).optional(),
    }).optional(),
    quiz: z.object({
      questions: z.array(QuizQuestionSchema),
    }),
    apply: z.object({
      instruction: z.string(),
      milestones: z.array(MilestoneSchema),
    }).optional(),
  }),
});

export type ValidatedChapter = z.infer<typeof ChapterSchema>;
