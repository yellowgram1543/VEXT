import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { ChapterSchema } from '../src/content/validation'
import { gradeQuiz, QuizQuestion, AnswerValue } from '../src/lib/quiz-grading'
import { checkBlockAnswer } from '../src/lib/block-grading'
import { getLocalChapterBySlug } from '../src/lib/content-loader'
import { toPublicChapter } from '../src/lib/public-chapter'
import type { Topic } from '../src/types'

// A1.4 Vector Spaces: the first real chapter WITHOUT an Apply stage.
// Needs the optional-Apply platform change (docs/OPTIONAL_APPLY.md) for the schema and loader tests.
// Correctness of code and numbers is checked by scripts/content/verify_chapter.py.
const FILE = path.join(__dirname, '../src/content/modules/linear-algebra/chapters/04-vector-spaces.json')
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

describe('A1.4 Vector Spaces', () => {
  it('has no Apply stage (it ends at the Test)', () => {
    expect(raw.stages.apply).toBeUndefined()
  })

  it('passes the content schema', () => {
    const r = ChapterSchema.safeParse(raw)
    if (!r.success) console.error(JSON.stringify(r.error.format(), null, 2))
    expect(r.success).toBe(true)
  })

  it('loads by slug without an invented Apply stage', () => {
    const ch = getLocalChapterBySlug('04-vector-spaces') as any
    expect(ch?._id).toBe('la-vector-spaces')
    expect(ch.apply).toBeUndefined()
    expect(ch.glossary.length).toBeGreaterThanOrEqual(6)
  })

  it('stated quiz answers score 100%', () => {
    expect(gradeQuiz(questions, rightAnswers())).toMatchObject({ score: 1, passed: true })
  })

  it('two wrong answers fail (below 80%)', () => {
    const r = gradeQuiz(questions, { ...rightAnswers(), q2: 1, q4: '3', q7: 0 })
    expect(r.passed).toBe(false)
  })

  it('multi-select needs exactly the right set', () => {
    const q1 = questions.find((q) => q.id === 'q1')!
    expect(gradeQuiz([q1], { q1: [3, 0, 2] }).score).toBe(1)
    expect(gradeQuiz([q1], { q1: [0, 2] }).score).toBe(0)
    expect(gradeQuiz([q1], { q1: [0, 1, 2, 3] }).score).toBe(0)
  })

  it('graded blocks accept their own answers and reject wrong ones', () => {
    expect(checkBlockAnswer(block('u-qc-which'), [0, 1]).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-which'), [0, 1, 2]).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-subspace'), 0).correct).toBe(true)
    expect(checkBlockAnswer(block('u-qc-subspace'), 3).correct).toBe(false)
    expect(checkBlockAnswer(block('u-qc-combo'), [[3], [1]]).correct).toBe(true)
    expect(checkBlockAnswer(block('r-spot'), 2).correct).toBe(true)
  })

  it('sends no answers, solutions or tests to the browser', () => {
    const pubObj = toPublicChapter(getLocalChapterBySlug('04-vector-spaces') as unknown as Topic) as any
    delete pubObj.reinforce?.practices // reflection prompts reveal their solution on purpose
    const pub = JSON.stringify(pubObj)
    for (const secret of ['"correctAnswer"', '"solution"', '"tests"', '"errorLine"', '"correctPairs"', '"correctOrder"', '"modelAnswer"']) {
      expect(pub, `public chapter leaks ${secret}`).not.toContain(secret)
    }
  })
})
