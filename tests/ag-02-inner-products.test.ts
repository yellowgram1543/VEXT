import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A2.2 Inner Products. Correctness of code and numbers is checked by
// scripts/content/verify_chapter.py; this file checks how the app treats the chapter.
const FILE = path.join(__dirname, '../src/content/modules/analytic-geometry/chapters/02-inner-products.json')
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

describe('A2.2 Inner Products', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 2 of analytic-geometry, with an Apply stage', () => {
    const ch = getLocalChapterBySlug('02-inner-products') as any
    expect(ch?._id).toBe('ag-inner-products')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q2: 0, q3: '5', q5: 0 })
    expect(r.passed).toBe(false)
  })

  it('matrix answers: the inner product matrix', () => {
    const q6 = questions.find((q) => q.id === 'q6')!
    expect(gradeQuiz([q6], { q6: [['5', '-2'], ['-2', '1']] as any }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: [['5', '2'], ['2', '1']] as any }).score).toBe(0) // sign of the cross term
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc-which'), [0, 2, 4]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-which'), [0, 3, 4]).correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 3).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(false)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('02-inner-products') as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
