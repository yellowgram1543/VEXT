import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion } from '../src/lib/quiz-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'

// The test-lab chapter is the fixture every platform change is checked against.
const file = path.join(__dirname, '../src/content/modules/test-lab/chapters/00-pipeline-test.json')
const raw = JSON.parse(fs.readFileSync(file, 'utf8'))
const questions = raw.stages.quiz.questions as QuizQuestion[]
const RIGHT = { 't-q1': 1, 't-q2': 0, 't-q3': '5', 't-q4': 2, 't-q5': [true, true, true] }

describe('test-lab fixture chapter', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(r.error.format())
    expect(r.success).toBe(true)
  })

  it('loads through the content loader', () => {
    const ch = getLocalChapterBySlug('00-pipeline-test') as any
    expect(ch?._id).toBe('test-pipeline')
    expect(ch.quiz.questions).toHaveLength(5)
    expect(ch.practice.exercises.map((e: any) => e.tab).sort()).toEqual(['coding', 'concept', 'math'])
  })

  it('all-correct answers pass with score 1', () => {
    expect(gradeQuiz(questions, RIGHT)).toMatchObject({ score: 1, passed: true })
  })

  it('one wrong answer still passes (exactly 80%)', () => {
    expect(gradeQuiz(questions, { ...RIGHT, 't-q1': 0 })).toMatchObject({ score: 0.8, passed: true })
  })

  it('two wrong answers fail (60%)', () => {
    const r = gradeQuiz(questions, { ...RIGHT, 't-q1': 0, 't-q5': [true, false, false] })
    expect(r.score).toBeCloseTo(0.6)
    expect(r.passed).toBe(false)
  })
})
