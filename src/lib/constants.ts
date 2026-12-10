import { StageType } from "@prisma/client";

export const STAGE_ORDER: StageType[] = [
  StageType.UNDERSTAND,
  StageType.REINFORCE,
  StageType.PRACTICE,
  StageType.TEST,
  StageType.APPLY,
];

export const STAGE_LABELS: Record<StageType, string> = {
  [StageType.UNDERSTAND]: 'Understand',
  [StageType.REINFORCE]: 'Reinforce',
  [StageType.PRACTICE]: 'Practice',
  [StageType.TEST]: 'Test',
  [StageType.APPLY]: 'Apply',
};

export const STAGE_DESCRIPTIONS: Record<StageType, string> = {
  [StageType.UNDERSTAND]: 'Build intuition and grasp the core concepts.',
  [StageType.REINFORCE]: 'Walk through worked examples and spot common pitfalls.',
  [StageType.PRACTICE]: 'Solve every exercise to unlock the test.',
  [StageType.TEST]: 'Check your mastery with graded questions.',
  [StageType.APPLY]: 'Design, implement, and stress-test a real solution.',
};
