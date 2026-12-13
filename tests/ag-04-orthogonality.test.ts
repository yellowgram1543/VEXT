import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A2.4 Orthogonality. Correctness of code and numbers is checked by
// scripts/content/verify_chapter.py; this file checks how the app treats the chapter.
const FILE = path.join(__dirname, '../src/content/modules/analytic-geometry/chapters/04-orthogonality.json')
const raw = JSON.parse(fs.readFileSync(FILE, 'utf8'))
const questions = raw.stages.quiz.questions as QuizQuestion[]
const blocks = [...raw.stages.understand.blocks, ...raw.stages.reinforce.blocks]
const block = (id: string) => blocks.find((b) => b.id === id)

function rightAnswers(): Record<string, AnswerValue> {
  return Object.fromEntries(
    questions.map((q) => [
      q.id,
      q.type === 'interview' || q.type === 'scenario'
        ? (q.correctAnswer as string[]).map(() => true)
        : (q.correctAnswer as AnswerValue),
    ])
  )
}

describe('A2.4 Orthogonality', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 4 of analytic-geometry, with an Apply stage', () => {
    const ch = getLocalChapterBySlug('04-orthogonality') as any
    expect(ch?._id).toBe('ag-orthogonality')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q2: 1, q3: '5', q5: 1 })
    expect(r.passed).toBe(false)
  })

  it('matrix answers: the Gram–Schmidt vector', () => {
    const q4 = questions.find((q) => q.id === 'q4')!
    expect(gradeQuiz([q4], { q4: [['0.8'], ['-0.6']] as any }).score).toBe(1)
    expect(gradeQuiz([q4], { q4: [['0.64'], ['-0.48']] as any }).score).toBe(0) // forgot to normalise
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc-pairs'), [0, 1, 2]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-pairs'), [0, 1, 3]).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-inv'), [[0.6, 0.8], [-0.8, 0.6]]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-inv'), [[0.6, -0.8], [0.8, 0.6]]).correct).toBe(false) // that's Q itself
    expect(checkBlockAnswer(block('u-qc-comp'), [[1], [-1], [1]]).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(true)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('04-orthogonality') as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
