export interface Module {
  _id: string;
  title: string;
  description: string;
  order: number;
  part?: 'A' | 'B' | 'C' | 'D' | 'E' | 'F';
  code?: string;
  slug?: { current: string };
  chapters?: Topic[];
  chapterCount?: number;
  chapterIds?: string[];
}

export interface Topic {
  _id: string;
  _type: 'topic' | 'chapter';
  title: string;
  slug: { current: string };
  order: number;
  glossary?: Array<{ term: string; definition: string; latex?: string }>;
  content?: any[]; // Legacy
  module?: {
    _id: string;
    title: string;
  };
  prevChapter?: {
    title: string;
    slug: { current: string };
  };
  nextChapter?: {
    title: string;
    slug: { current: string };
  };
  understand?: {
    content: any[];
    blocks?: any[];
    visualizer?: string;
    visualizerData?: any;
  };
  reinforce?: {
    practices?: any[];
    blocks?: any[];
  };
  practice?: {
    exercises: any[];
  };
  quiz?: {
    questions: QuizQuestion[];
  };
  apply?: {
    instruction: string;
    initialCode?: string;
    tests?: string;
    milestones?: any[];
    spec: any[];
    sandbox: {
      runtime: string;
      entryPoint: string;
      requirements: string[];
    };
  };
  validationErrors?: string[];
}

export interface QuizQuestion {
  id: string;
  type: 'mcq' | 'true-false' | 'scenario' | 'debugging' | 'interpretation' | 'model-selection' | 'interview' | 'numerical' | 'ordering' | 'image-analysis';
  question: string;
  options?: string[];
  correctAnswer: string | number | string[];
  explanation: string;
  code?: string;
  image?: string;
  hint?: string;
}
