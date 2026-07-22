import { QuestionType } from '@/components/stages/QuizCell';

export interface ModuleContent {
  _id: string;
  id: string;
  order: number;
  title: string;
  description: string;
  chapters: ChapterContent[];
}

export interface ChapterContent {
  _id: string;
  id: string;
  slug: string;
  title: string;
  stages: {
    understand: UnderstandStage;
    reinforce: ReinforceStage;
    practice: PracticeStage;
    quiz: QuizStage;
    apply: ApplyStage;
  };
}

export interface UnderstandStage {
  content: any[]; // PortableText blocks
  blocks: any[]; // Pedagogical toolkit blocks
  visualizer?: string;
  visualizerData?: any;
}

export interface ReinforceStage {
  blocks: any[];
}

export interface PracticeStage {
  tabs: {
    coding?: {
      questions: {
        id: string;
        instruction: string;
        initialCode: string;
        solution: string;
        hints: string[];
      }[];
    };
    math?: {
      questions: {
        id: string;
        question: string;
        hint?: string;
        answer: string;
      }[];
    };
    concept?: {
      questions: {
        id: string;
        question: string;
        options: string[];
        correctAnswer: number;
        explanation?: string;
        checklist?: string[];
        // 7-Point Rubric Fields
        scenario?: string;
        observation?: string;
        why?: string;
        commonMistake?: string;
        realWorldImplication?: string;
        mentalModel?: string;
      }[];
    };
  };
}

export interface QuizStage {
  questions: {
    id: string;
    type: QuestionType;
    question: string;
    options?: string[];
    correctAnswer: any;
    explanation: string;
    hint?: string;
    dimension: 'Theory' | 'Numerical' | 'Coding' | 'Practical' | 'Intuition' | 'Arch';
  }[];
}

export interface ApplyStage {
  instruction: string;
  milestones: {
    id: string;
    title: string;
    description: string;
  }[];
}
