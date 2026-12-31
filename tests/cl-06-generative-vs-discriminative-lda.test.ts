import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

const FILE = path.join(
  __dirname,
  '../src/content/modules/classification/chapters/06-generative-vs-discriminative-lda.json'
)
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

describe('B3.6 Generative vs. Discriminative Models & LDA', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 6 of classification, with an Apply stage', () => {
    const ch = getLocalChapterBySlug('06-generative-vs-discriminative-lda') as any
    expect(ch?._id).toBe('cl-generative-lda')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('three wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q3: 0, q4: '99', q5: 0 })
    expect(r.passed).toBe(false)
  })

  it('numeric answers accept fractions and decimals within tolerance', () => {
    const q6 = questions.find((q) => q.id === 'q6')!
    expect(gradeQuiz([q6], { q6: '3' }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: '6/2' }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: '12' }).score).toBe(0) // multiplied by the variance instead of dividing
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc'), '4').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc'), '3').correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 1).correct).toBe(false)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(
      getLocalChapterBySlug('06-generative-vs-discriminative-lda') as unknown as Topic
    ) as any
    delete pubObj.reinforce?.practices
    const pub = JSON.stringify(pubObj)
    for (const secret of [
      '"correctAnswer"',
      '"solution"',
      '"tests"',
      '"errorLine"',
      '"correctPairs"',
      '"modelAnswer"',
    ]) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
