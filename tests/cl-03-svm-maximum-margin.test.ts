import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// B3.3 SVM Maximum Margin. The numbers and code are checked by
// scripts/content/verify_chapter.py; this file checks chapter integration.
const FILE = path.join(__dirname, '../src/content/modules/classification/chapters/03-svm-maximum-margin.json')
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

describe("B3.3 SVM Maximum Margin", () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 3 of classification, with an Apply stage', () => {
    const ch = getLocalChapterBySlug('03-svm-maximum-margin') as any
    expect(ch?._id).toBe('cl-svm-margin')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('three wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q3: 0, q4: '1', q5: 0 })
    expect(r.passed).toBe(false)
  })

  it('numeric answers', () => {
    const q6 = questions.find((q) => q.id === 'q6')!
    expect(gradeQuiz([q6], { q6: '35' }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: '35.0' }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: '10' }).score).toBe(0) // the width, not the border
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc'), '0.4').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc'), '0.2').correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-dist'), '4').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-dist'), '40').correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-alpha'), '0.5').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-alpha'), '1').correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 1).correct).toBe(false)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('03-svm-maximum-margin') as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
