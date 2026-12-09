import { describe, it, expect } from 'vitest'
import { gradeQuiz, checkCorrect, QuizQuestion, DEMO_QUESTIONS, questionsOrDemo } from '../src/lib/quiz-grading'
import { compareMath } from '../src/lib/evaluators/math'

const questions: QuizQuestion[] = [
  { id: 'q1', type: 'mcq', question: '', options: ['a', 'b', 'c'], correctAnswer: 1, explanation: '', dimension: 'Theory' },
  { id: 'q2', type: 'numerical', question: '', correctAnswer: '4', explanation: '', dimension: 'Numerical' },
  { id: 'q3', type: 'true-false', question: '', options: ['True', 'False'], correctAnswer: 0, explanation: '', dimension: 'Theory' },
  { id: 'q4', type: 'interview', question: '', correctAnswer: ['p1', 'p2', 'p3'], explanation: '', dimension: 'Intuition' },
  { id: 'q5', type: 'mcq', question: '', options: ['a', 'b'], correctAnswer: 0, explanation: '', dimension: 'Coding' },
]

describe('Quiz grading (server and client share this)', () => {
  it('scores all-correct answers as 1 and passes', () => {
    const r = gradeQuiz(questions, { q1: 1, q2: ' 4 ', q3: 0, q4: [true, true, true], q5: 0 })
    expect(r.score).toBe(1)
    expect(r.passed).toBe(true)
    expect(r.breakdown.Theory).toEqual({ total: 2, correct: 2 })
  })

  it('fails below 80%', () => {
    const r = gradeQuiz(questions, { q1: 1, q2: '4', q3: 1, q4: [true, false, false], q5: 0 })
    expect(r.score).toBeCloseTo(0.6)
    expect(r.passed).toBe(false)
  })

  it('treats missing answers as wrong', () => {
    const r = gradeQuiz(questions, {})
    expect(r.score).toBe(0)
    expect(r.passed).toBe(false)
  })

  it('does not let a short checklist pass a longer rubric', () => {
    // Sending [true] for a 3-point rubric used to count as 100% ticked.
    expect(checkCorrect(questions[3], [true])).toBe(false)
    expect(checkCorrect(questions[3], [true, true, true])).toBe(true)
  })

  it('falls back to demo questions when a chapter has none', () => {
    expect(questionsOrDemo([])).toBe(DEMO_QUESTIONS)
    expect(questionsOrDemo(questions)).toBe(questions)
  })

  it('grades numerical answers with tolerance and fractions', () => {
    const tolQuestion: QuizQuestion = {
      id: 'q-tol',
      type: 'numerical',
      question: 'What is 2/3?',
      correctAnswer: '0.67',
      tolerance: 0.01,
      explanation: '2/3 is approximately 0.67.',
    }

    expect(checkCorrect(tolQuestion, '0.666')).toBe(true)
    expect(checkCorrect(tolQuestion, '2/3')).toBe(true)
    expect(checkCorrect(tolQuestion, '0.67')).toBe(true)
    expect(checkCorrect(tolQuestion, '0.7')).toBe(false)
    expect(checkCorrect(tolQuestion, 'abc')).toBe(false)
    expect(checkCorrect(tolQuestion, '1/0')).toBe(false)
    expect(checkCorrect(tolQuestion, 'process.exit(1)')).toBe(false)
  })

  it('supports numerical tolerance in practice math while keeping symbolic comparison', () => {
    expect(compareMath('0.666', '0.67', 0.01)).toBe(true)
    expect(compareMath('2/3', '0.67', 0.01)).toBe(true)
    expect(compareMath('0.7', '0.67', 0.01)).toBe(false)
    expect(compareMath('1/0', '0.67', 0.01)).toBe(false)
    expect(compareMath('x + x', '2x')).toBe(true)
  })
})
