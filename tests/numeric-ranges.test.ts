import { describe, it, expect } from 'vitest'
import { checkCorrect, compareNumericWithTolerance as same, type QuizQuestion } from '../src/lib/quiz-grading'
import { compareMath } from '../src/lib/evaluators/math'
import { checkBlockAnswer } from '../src/lib/block-grading'

describe('numeric answers that may vary a little', () => {
  it('accepts everything inside a range, and nothing outside', () => {
    for (const ok of ['0.85', '0.9', '0.95', 0.9, '9/10', '90%']) expect(same(ok, '0.85..0.95')).toBe(true)
    for (const no of ['0.84', '0.96', '', 'abc', '0.85..0.95']) expect(same(no, '0.85..0.95')).toBe(false)
    expect(same('-2', '-3..-1')).toBe(true)
    expect(same('0.84', '0.85..0.95', 0.02)).toBe(true)
  })

  it('accepts what rounds to an answer with two or more decimals', () => {
    expect(same('0.333', '0.33')).toBe(true)
    expect(same('1/3', '0.33')).toBe(true)
    expect(same('0.34', '0.33')).toBe(false)
    expect(same('0.52', '0.5')).toBe(false)
    expect(same('4.01', '4')).toBe(false)
    expect(same('0.333', '0.33', 0.001)).toBe(false) // a stated tolerance wins
  })

  it('reads the usual ways of writing numbers', () => {
    expect(same('1,200', '1200')).toBe(true)
    expect(same('1e-5', '0.00001')).toBe(true)
    expect(same('−3', '-3')).toBe(true)
    expect(same('97%', '97')).toBe(true)
    expect(same('97%', '0.97')).toBe(true)
    expect(same('1,2', '12')).toBe(false)
  })

  it('works in practice, the quiz, and blocks', () => {
    expect(compareMath('0.9', '0.85..0.95')).toBe(true)
    expect(compareMath('0.5', '0.85..0.95')).toBe(false)
    expect(compareMath('x', '0.85..0.95')).toBe(false)
    expect(compareMath('sqrt(4)', '2')).toBe(true)
    const q = { id: 'q', type: 'numerical', question: '', correctAnswer: '10..20', explanation: '' } as QuizQuestion
    expect(checkCorrect(q, '12')).toBe(true)
    expect(checkCorrect(q, '21')).toBe(false)
    const fill = { type: 'fill-step', data: { steps: [{ blank: true, prompt: '', answer: '0.5..0.6' }] } }
    expect(checkBlockAnswer(fill, { stepIndex: 0, answer: '0.55' }).correct).toBe(true)
    const quick = { type: 'quick-check', data: { format: 'numeric', answer: '0.33' } }
    expect(checkBlockAnswer(quick, '0.3333').correct).toBe(true)
  })
})
