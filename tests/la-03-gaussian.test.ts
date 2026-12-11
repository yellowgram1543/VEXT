import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A1.3 Gaussian Elimination. Correctness of code and numbers is checked by
// scripts/content/verify_chapter.py; this file checks how the app treats the chapter.
const FILE = path.join(__dirname, '../src/content/modules/linear-algebra/chapters/03-gaussian-elimination.json')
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

describe('A1.3 Gaussian Elimination', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 3 of linear-algebra and loads by slug', () => {
    const ch = getLocalChapterBySlug('03-gaussian-elimination') as any
    expect(ch?._id).toBe('la-gaussian')
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
    expect(ch.understand.blocks.filter((b: any) => b.type === 'visualizer').length).toBe(2)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q3: '3', q6: 1, q7: 0 })
    expect(r.passed).toBe(false)
  })

  it('accepts equivalent forms in matrix answers', () => {
    const q2 = questions.find((q) => q.id === 'q2')!
    expect(gradeQuiz([q2], { q2: [['1', '0', '1', '1'], ['0', '1', '1', '3']] as any }).score).toBe(1)
    expect(gradeQuiz([q2], { q2: [['1.0', '0', '2/2', '1'], ['0', '1', '1', '3.0']] as any }).score).toBe(1)
    expect(gradeQuiz([q2], { q2: [['1', '1', '2', '4'], ['0', '1', '1', '3']] as any }).score).toBe(0)
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc-augmented'), [[2, -1, 5], [1, 3, -1]]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-augmented'), [[2, 1, 5], [1, 3, -1]]).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-ref'), 1).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-ref'), 0).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-free'), '1').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-free'), '2').correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 1).correct).toBe(true)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('03-gaussian-elimination') as unknown as Topic) as any
    // Reinforce reflection prompts reveal their solution on purpose (ungraded), so leave them out.
    delete pubObj.reinforce?.practices
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"correctOrder"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
