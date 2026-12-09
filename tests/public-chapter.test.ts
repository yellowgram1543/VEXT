import { describe, it, expect } from 'vitest';
import { getLocalChapterBySlug } from '../src/lib/content-loader';
import { toPublicChapter } from '../src/lib/public-chapter';
import type { Topic } from '../src/types';

describe('toPublicChapter (T5 answer sanitization)', () => {
  it('strips correctAnswer, answer, expected, solution, and tests from graded stages', () => {
    const raw = getLocalChapterBySlug('00-pipeline-test') as unknown as Topic;
    expect(raw).not.toBeNull();

    const pub = toPublicChapter(raw);
    const quizJson = JSON.stringify(pub.quiz);
    const practiceJson = JSON.stringify(pub.practice);
    const applyJson = JSON.stringify(pub.apply);

    // Quiz: no correctAnswer or explanation; interview keeps rubric
    expect(quizJson).not.toContain('"correctAnswer"');
    expect(quizJson).not.toContain('"explanation"');
    const interviewQ = (pub.quiz?.questions as unknown as Array<{ id: string; rubric?: string[] }>)?.find(
      (q) => q.id === 't-q5'
    );
    expect(interviewQ?.rubric).toHaveLength(3);

    // Practice: no answer, expected, solution, tests, correctAnswer, explanation
    expect(practiceJson).not.toContain('"answer"');
    expect(practiceJson).not.toContain('"expected"');
    expect(practiceJson).not.toContain('"solution"');
    expect(practiceJson).not.toContain('"tests"');
    expect(practiceJson).not.toContain('"correctAnswer"');
    expect(practiceJson).not.toContain('"explanation"');

    // Apply: no tests at stage or milestone level
    expect(applyJson).not.toContain('"tests"');
  });
});
