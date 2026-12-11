import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A1.2 Matrices. Correctness of code and numbers is checked by
// scripts/content/verify_chapter.py; this file checks how the app treats the chapter.
const FILE = path.join(__dirname, '../src/content/modules/linear-algebra/chapters/02-matrices.json')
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

describe('A1.2 Matrices', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 2 of linear-algebra and loads by slug', () => {
    const ch = getLocalChapterBySlug('02-matrices') as any
    expect(ch?._id).toBe('la-matrices')
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q3: 0, q7: 1, q9: '2' })
    expect(r.passed).toBe(false)
  })

  it('accepts equivalent forms: fractions and rounding in matrix answers', () => {
    const q6 = questions.find((q) => q.id === 'q6')!
    expect(gradeQuiz([q6], { q6: [['0.4', '-0.2'], ['-0.1', '0.3']] as any }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: [['2/5', '-1/5'], ['-1/10', '3/10']] as any }).score).toBe(1)
    expect(gradeQuiz([q6], { q6: [['0.4', '0.2'], ['-0.1', '0.3']] as any }).score).toBe(0)
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc-size'), 1).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-size'), 2).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-add'), [[6, -1], [4, 8]]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-inverse'), [[1, -1], [-1, 2]]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-inverse'), [[1, 1], [1, 2]]).correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 3).correct).toBe(true)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('02-matrices') as unknown as Topic) as any
    // Reinforce reflection prompts reveal their solution on purpose (ungraded), so leave them out.
    delete pubObj.reinforce?.practices
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
