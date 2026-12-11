import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A1.1 Systems of Linear Equations. Correctness of code and numbers is checked by
// scripts/content/verify_chapter.py; this file checks how the app treats the chapter.
const FILE = path.join(__dirname, '../src/content/modules/linear-algebra/chapters/01-systems-of-equations.json')
const raw = JSON.parse(fs.readFileSync(FILE, 'utf8'))
const questions = raw.stages.quiz.questions as QuizQuestion[]
const blocks = [...raw.stages.understand.blocks, ...raw.stages.reinforce.blocks]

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

describe('A1.1 Systems of Linear Equations', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is the first chapter of the linear-algebra module and loads by slug', () => {
    const ch = getLocalChapterBySlug('01-systems-of-equations') as any
    expect(ch?._id).toBe('la-systems')
    expect(ch.glossary.length).toBeGreaterThanOrEqual(5)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q1: 0, q4: 0, q6: '3' })
    expect(r.passed).toBe(false)
  })

  it('quiz ordering items are not stored in the correct order', () => {
    const q9 = questions.find((q) => q.id === 'q9')! as any
    expect(q9.correctAnswer).not.toEqual(q9.items.map((_: unknown, i: number) => i))
  })

  it('accepts equivalent numeric and matrix answers', () => {
    const q3 = questions.find((q) => q.id === 'q3')!
    expect(gradeQuiz([q3], { q3: [['-1'], ['-1']] as any }).score).toBe(1)
    const q2 = questions.find((q) => q.id === 'q2')!
    expect(gradeQuiz([q2], { q2: '3.0' }).score).toBe(1)
  })

  it('graded blocks accept their own answers', () => {
    const qc = blocks.find((b) => b.id === 'u-qc-linear')
    expect(checkBlockAnswer(qc, [0, 2]).correct).toBe(true)
    expect(checkBlockAnswer(qc, [0, 1, 2]).correct).toBe(false)
    const cols = blocks.find((b) => b.id === 'u-qc-columns')
    expect(checkBlockAnswer(cols, [[6], [3]]).correct).toBe(true)
    const spot = blocks.find((b) => b.id === 'r-spot')
    expect(checkBlockAnswer(spot, 3).correct).toBe(true)
    expect(checkBlockAnswer(spot, 2).correct).toBe(false)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('01-systems-of-equations') as unknown as Topic) as any
    // Reinforce reflection prompts reveal their solution on purpose (ungraded), so leave them out.
    delete pubObj.reinforce?.practices
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctOrder"', '"answer":[0,2]']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
