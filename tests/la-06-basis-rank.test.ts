import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A1.6 Basis and Rank. Correctness of code and numbers is checked by
// scripts/content/verify_chapter.py; this file checks how the app treats the chapter.
const FILE = path.join(__dirname, '../src/content/modules/linear-algebra/chapters/06-basis-and-rank.json')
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

describe('A1.6 Basis and Rank', () => {
  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('is chapter 6 of linear-algebra, with an Apply stage', () => {
    const ch = getLocalChapterBySlug('06-basis-and-rank') as any
    expect(ch?._id).toBe('la-basis-rank')
    expect(ch.apply?.milestones).toHaveLength(3)
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q1: '3', q3: 1, q7: 0 })
    expect(r.passed).toBe(false)
  })

  it('accepts equivalent matrix answers', () => {
    const q5 = questions.find((q) => q.id === 'q5')!
    expect(gradeQuiz([q5], { q5: [['3'], ['-1']] as any }).score).toBe(1)
    expect(gradeQuiz([q5], { q5: [['6/2'], ['-1.0']] as any }).score).toBe(1)
    expect(gradeQuiz([q5], { q5: [['3'], ['1']] as any }).score).toBe(0)
  })

  it('multi-select needs exactly the right set', () => {
    const q4 = questions.find((q) => q.id === 'q4')!
    expect(gradeQuiz([q4], { q4: [1, 0] }).score).toBe(1)
    expect(gradeQuiz([q4], { q4: [0, 1, 4] }).score).toBe(0)
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc-coords'), [[3], [1]]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-coords'), [[1], [3]]).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-dim'), '2').correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-dim'), '3').correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-rank2'), [0, 1, 2]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-rank2'), [0, 1, 2, 3]).correct).toBe(false)
    expect(checkBlockAnswer(block('r-spot'), 3).correct).toBe(true)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('06-basis-and-rank') as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
