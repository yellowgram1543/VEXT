import { describe, it, expect } from 'vitest';
import { getLocalChapterBySlug } from '../src/lib/content-loader';
import { toPublicChapter, SECRET_BLOCK_FIELDS } from '../src/lib/public-chapter';
import type { Topic } from '../src/types';

describe('toPublicChapter (T5 & C0.7 answer sanitization)', () => {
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

  it('strips secret fields from Understand/Reinforce blocks, nested go-deeper blocks, and visualizerData while keeping prediction-prompt public', () => {
    const syntheticChapter = {
      _id: 'synthetic-leak-test',
      title: 'Leak Test',
      slug: { current: 'leak-test' },
      understand: {
        blocks: [
          {
            id: 'qc-1',
            type: 'quick-check',
            data: { question: '2+2?', format: 'numeric', answer: '4', explanation: 'Four' },
          },
          {
            id: 'fs-1',
            type: 'fill-step',
            data: {
              steps: [{ blank: true, prompt: '?', answer: '49', expected: '49' }],
            },
          },
          {
            id: 'ste-1',
            type: 'spot-the-error',
            data: { lines: ['a', 'b'], errorLine: 1 },
          },
          {
            id: 'do-1',
            type: 'drag-order',
            data: { items: ['First', 'Second', 'Third'], correctOrder: [0, 1, 2] },
          },
          {
            id: 'm-1',
            type: 'matching',
            data: {
              left: ['A', 'B'],
              right: ['1', '2'],
              correctPairs: [
                [0, 0],
                [1, 1],
              ],
            },
          },
          {
            id: 'eb-1',
            type: 'explain-back',
            data: { prompt: 'Explain', modelAnswer: 'Secret model answer', rubric: ['Point 1'] },
          },
          {
            id: 'gd-1',
            type: 'go-deeper',
            title: 'Extra',
            data: {
              level: 'optional',
              blocks: [
                {
                  id: 'nested-qc',
                  type: 'quick-check',
                  data: { question: 'Nested?', format: 'numeric', answer: '99' },
                },
              ],
            },
          },
          {
            id: 'viz-ts',
            type: 'visualizer',
            data: {
              lens: 'tensor-shape',
              visualizerData: {
                steps: [{ label: 'Pool', shape: [32, 16, 14, 14] }],
                quiz: [{ atStep: 0, answer: [32, 16, 14, 14] }],
              },
            },
          },
          {
            id: 'pred-keep',
            type: 'prediction-prompt',
            content: 'Predict',
            data: { answer: 'Visible prediction reality', explanation: 'Why' },
          },
        ],
      },
      reinforce: {
        blocks: [
          {
            id: 'rc-1',
            type: 'quick-check',
            data: { question: 'Reinforce?', format: 'choice', options: ['x', 'y'], answer: 1 },
          },
        ],
      },
    } as unknown as Topic;

    const pub = toPublicChapter(syntheticChapter);

    const nonPredictionUnderstand = (pub.understand?.blocks || []).filter(
      (b: { id?: string }) => b.id !== 'pred-keep'
    );
    const understandJson = JSON.stringify(nonPredictionUnderstand);
    const reinforceJson = JSON.stringify(pub.reinforce?.blocks || []);

    for (const secret of SECRET_BLOCK_FIELDS) {
      expect(understandJson).not.toContain(`"${secret}"`);
      expect(reinforceJson).not.toContain(`"${secret}"`);
    }

    // prediction-prompt remains public per PHASE_1_NOTES
    const pred = (pub.understand?.blocks || []).find(
      (b: { id?: string }) => b.id === 'pred-keep'
    ) as { data?: { answer?: string } } | undefined;
    expect(pred?.data?.answer).toBe('Visible prediction reality');

    // drag-order and matching are deterministically shuffled
    const dragOrder = nonPredictionUnderstand.find((b: { id?: string }) => b.id === 'do-1') as {
      data: { items: string[] };
    };
    expect(dragOrder.data.items).not.toEqual(['First', 'Second', 'Third']);
    expect([...dragOrder.data.items].sort()).toEqual(['First', 'Second', 'Third']);
  });
});
